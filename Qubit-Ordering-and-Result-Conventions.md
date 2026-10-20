# Qubit Ordering and Result Conventions

Learn how qubit labels, basis states, statevector indices, probability entries, sample columns, and count keys correspond in FlagQuantum.

**Version:** FlagQuantum 0.3.1. All three complete examples were verified using local CPU execution on macOS Apple Silicon, Python 3.12.14, and PyTorch 2.14.1. The measurement examples below use the **computational basis**. Read [Installation and Compatibility](Installation-and-Compatibility) for setup and [Core Concepts](Core-Concepts) for circuits and output requests.

**Formula/code review — October 20, 2026:** The equations are paired with code excerpts, and the local CPU examples were re-run with Python 3.12.14 and PyTorch 2.13.0. See the [review record](Documentation-Guide#formula-and-code-review-october-20-2026) for executed commands, distributed checks, and untested hardware/provider paths. Earlier environment and output records are retained.

## 1. Qubit 0 Is the Most-significant Bit

FlagQuantum writes an `n`-qubit basis state in this order:

```math
|q_0\;q_1\;\ldots\;q_{n-1}\rangle.
```

| Formula / mathematical operation | Corresponding code excerpt | Check / interpretation |
| --- | --- | --- |
| $`\lvert q_0q_1\cdots q_{n-1}\rangle`$ | `bitstring = format(index, "03b")` | ordering_indices.py renders the three-qubit basis label with leading zeros. |
| $`X_0\lvert000\rangle=\lvert100\rangle`$ | `fq.Circuit(3).x(0)` | The occupied index is 4; the first printed bit belongs to qubit 0. |


Qubit 0 is on the **left**, with the largest binary weight. Qubit `n-1` is on the **right**, with the smallest weight. This is the big-endian qubit convention.

For three qubits, `|100>` means qubit 0 is 1, qubit 1 is 0, and qubit 2 is 0. It does not mean that qubit 2 is 1. Unless an input state is supplied, the circuit starts in `|000>`.

This convention describes qubit significance in numerical representations. It does not describe a processor's byte order, the visual placement of wires in a diagram, or the argument roles of a controlled gate. `.cx(0, 1)` always identifies qubit 0 as the control and qubit 1 as the target.

## 2. Convert a Basis State to a Statevector Index

Let `bq` be the bit value on logical qubit `q`. The zero-based statevector index is:

```math
k = \sum_{q=0}^{n-1} b_q\,2^{n-1-q}.
```

| Formula / mathematical operation | Corresponding code excerpt | Check / interpretation |
| --- | --- | --- |
| $`k=\sum_q b_q2^{n-1-q}`$ | `int(bitstring, 2)` | Parse the full-register basis label. |
| $`k(X_q\lvert000\rangle)=2^{2-q}`$ | `assert index == 2 ** (2 - qubit)` | ordering_indices.py checks weights 4, 2, 1 for the three logical qubits. |


For three qubits, this becomes `k = 4*b0 + 2*b1 + b2`.

| Basis state | Qubit 0 | Qubit 1 | Qubit 2 | Vector index |
| --- | --- | --- | --- | --- |
| `000` | 0 | 0 | 0 | 0 |
| `001` | 0 | 0 | 1 | 1 |
| `010` | 0 | 1 | 0 | 2 |
| `011` | 0 | 1 | 1 | 3 |
| `100` | 1 | 0 | 0 | 4 |
| `101` | 1 | 0 | 1 | 5 |
| `110` | 1 | 1 | 0 | 6 |
| `111` | 1 | 1 | 1 | 7 |

In Python, `int(bitstring, 2)` converts a full-register bitstring to its index, and `format(index, f"0{n}b")` converts the index back to an `n`-bit string, preserving leading zeros. The value of qubit `q` can also be recovered with `(index >> (n - 1 - q)) & 1`.

### Amplitudes and Probabilities Share Indices

If `psi[k]` is a statevector amplitude, then the corresponding computational-basis probability is:

```math
p[k] = |\psi[k]|^2.
```

| Formula / mathematical operation | Corresponding code excerpt | Check / interpretation |
| --- | --- | --- |
| $`p[k]=\lvert\psi[k]\rvert^2`$ | `amplitudes.abs().square()` | Compare with result.probabilities[0] using torch.allclose(..., atol=1e-6) in ordering_indices.py. |


Amplitudes can be complex and carry phase information. Probabilities are real and nonnegative. Two states can have the same computational-basis probabilities but different phases, so a probability vector does not reconstruct a general statevector.

### Example 1: Flip Each Qubit and Check Its Index

Save as `ordering_indices.py`:

```python
import torch
import flagquantum as fq

for qubit in (0, 1, 2):
    result = fq.run(fq.Circuit(3).x(qubit), outputs=fq.probabilities())
    amplitudes = result.statevector()[0]
    probabilities = result.probabilities[0]
    index = int(probabilities.argmax().item())
    bitstring = format(index, "03b")
    print(f"X({qubit}): |{bitstring}>, index={index}, amplitude={amplitudes[index].real.item():.1f}, probability={probabilities[index].item():.1f}")
    assert index == 2 ** (2 - qubit)
    assert torch.allclose(probabilities, amplitudes.abs().square(), atol=1e-6)

print("Statevector shape:", tuple(result.statevector().shape))
print("Probability shape:", tuple(result.probabilities.shape))
print("Index checks passed.")
```

Run `python ordering_indices.py`. Expected output:

```text
X(0): |100>, index=4, amplitude=1.0, probability=1.0
X(1): |010>, index=2, amplitude=1.0, probability=1.0
X(2): |001>, index=1, amplitude=1.0, probability=1.0
Statevector shape: (1, 8)
Probability shape: (1, 8)
Index checks passed.
```

Each loop iteration creates a fresh circuit. The example prints the real part of the occupied amplitude because these particular X-only circuits produce the real amplitude +1; arbitrary circuits can produce complex amplitudes.

`result.statevector()` is a method. `result.probabilities` is a property. The `[0]` in each case selects the first batch entry, not logical qubit 0.

## 3. Understand Result Shapes and Batch Entries

For the local statevector workflow used here, with batch size `B`, `n` circuit qubits, `m` selected measurement qubits, and `S` shots:

| Result | Shape or container | How to interpret it |
| --- | --- | --- |
| `result.statevector()` | `(B, 2**n)` | Complex amplitudes of the full register, when exposed by the execution path |
| Full `result.probabilities` | `(B, 2**n)` | Exact computational-basis probabilities in full-register order |
| Selected `result.probabilities` | `(B, 2**m)` | Marginal probabilities in the requested qubit order |
| A computational-basis sample record's `.value` | `(B, S, m)` | One bit per requested qubit for each shot |
| `result.counts` | A list of `B` dictionaries | One outcome-frequency dictionary per batch entry |

For a single circuit, `B=1`, and the batch dimension remains present. `result.probabilities[0]` gives one probability vector; `result.counts[0]` gives one count dictionary. A single sample is `samples[0, shot_index]`.

Request an output before accessing it. A statevector may be unavailable on other execution targets even when measurements are available. Named measurement records are useful when an execution requests several outputs, as in Example 2.

## 4. Selected Qubits Define Their Own Output Order

When a measurement selects a subset of qubits, the first qubit in the request is the most-significant bit **of that output**. Qubit labels do not need to be consecutive or ascending.

For `qubits=[a0, a1, ..., a(m-1)]`, the selected outcome index is:

```math
j = \sum_{r=0}^{m-1} b_{a_r}\,2^{m-1-r}.
```

| Formula / mathematical operation | Corresponding code excerpt | Check / interpretation |
| --- | --- | --- |
| $`j=\sum_r b_{a_r}2^{m-1-r}`$ | `index = int(probabilities.argmax().item())` | ordering_measurements.py requests probabilities in the tuple qubits. |
| $`j=\mathrm{int}(b_{a_0}\cdots b_{a_{m-1}},2)`$ | `assert index == int(expected_bits, 2)` | Reversing the requested order from (0, 2) to (2, 0) changes index 2 to 1. |


The bit weights depend on positions in the requested list, not on the original qubit labels. Selecting a subset does not renumber the circuit's logical qubits.

For the full-register state `|100>`:

| Requested order | Output bits | Probability index | Sample row | Count key |
| --- | --- | --- | --- | --- |
| `[0, 1, 2]` | `100` | 4 | `[1, 0, 0]` | `100` |
| `[0, 2]` | `10` | 2 | `[1, 0]` | `10` |
| `[2, 0]` | `01` | 1 | `[0, 1]` | `01` |

A selected probability vector is a **marginal distribution**: probabilities of all full-register states matching the selected bits are added together. Selecting qubits is not the same as taking an arbitrary slice of the full probability vector, and it does not condition on the unselected qubits being zero.

### Example 2: Match Probabilities, Samples, and Counts

Save as `ordering_measurements.py`:

```python
import flagquantum as fq

circuit = fq.Circuit(3).x(0)
for qubits in ((0, 1, 2), (0, 2), (2, 0)):
    result = fq.run(
        circuit,
        outputs=[
            fq.probabilities(qubits=qubits),
            fq.samples(qubits=qubits, name="bits"),
            fq.counts(qubits=qubits),
        ],
        shots=4,
        options=fq.ExecutionOptions(seed=7),
    )
    probabilities = result.probabilities[0]
    samples = result.measurement("bits").value
    counts = result.counts[0]
    expected_bits = "".join("1" if qubit == 0 else "0" for qubit in qubits)
    index = int(probabilities.argmax().item())
    print("Qubit order:", list(qubits))
    print("Probability index:", index)
    print("Sample shape:", tuple(samples.shape))
    print("First sample:", samples[0, 0].tolist())
    print("Counts:", counts)
    assert index == int(expected_bits, 2)
    assert counts == {expected_bits: 4}
    assert samples[0].tolist() == [[int(bit) for bit in expected_bits]] * 4

print("Measurement order checks passed.")
```

Run `python ordering_measurements.py`. Expected output:

```text
Qubit order: [0, 1, 2]
Probability index: 4
Sample shape: (1, 4, 3)
First sample: [1, 0, 0]
Counts: {'100': 4}
Qubit order: [0, 2]
Probability index: 2
Sample shape: (1, 4, 2)
First sample: [1, 0]
Counts: {'10': 4}
Qubit order: [2, 0]
Probability index: 1
Sample shape: (1, 4, 2)
First sample: [0, 1]
Counts: {'01': 4}
Measurement order checks passed.
```

`result.measurement("bits").value` selects the named sample record. Its last-axis column `r` corresponds to `qubits[r]`. The default computational-basis counts in this API use binary-string keys and retain the selected bit width, including leading zeros. Keys with zero observed frequency need not appear.

The sampled state in this example is deterministic, so all four shots agree. This lets the example check ordering without random fluctuations. Samples and counts are separate output requests; do not assume that they expose the same underlying set of random draws.

For a count key, `int(key, 2)` gives its index in the **selected** probability vector. It is a full-register index only when the selection is the full register in logical qubit order. Keep the selection alongside the count dictionary when saving results.

## 5. Exact Probabilities and Shot Counts Are Different

`fq.probabilities()` returns an exact distribution up to numerical precision on this simulator path. `fq.samples()` and `fq.counts()` request random draws and need a shot count. Counts sum to the number of shots, while relative frequencies approximate the corresponding probabilities.

For a Bell state, the exact probabilities of `00` and `11` are each 0.5. A 1,000-shot experiment need not return exactly 500 of each. The code below checks the valid outcome set and total, without presenting a random split as a universal expected result.

### Example 3: Interpret Bell-state Measurements

Save as `ordering_bell.py`:

```python
import torch
import flagquantum as fq

circuit = fq.Circuit(2).h(0).cx(0, 1)
exact = fq.run(circuit, outputs=fq.probabilities()).probabilities[0]
sampled = fq.run(
    circuit,
    outputs=fq.counts(),
    shots=1000,
    options=fq.ExecutionOptions(seed=7),
)
counts = sampled.counts[0]
total = sum(counts.values())
valid_keys = set(counts).issubset({"00", "11"})

print("Exact probabilities:", [round(p.item(), 6) for p in exact])
print("Total shots:", total)
print("Only 00/11 observed:", valid_keys)
assert torch.allclose(exact, torch.tensor([0.5, 0.0, 0.0, 0.5]), atol=1e-6)
assert total == 1000 and valid_keys
print("Bell measurement checks passed.")
```

Run `python ordering_bell.py`. Expected output:

```text
Exact probabilities: [0.5, 0.0, 0.0, 0.5]
Total shots: 1000
Only 00/11 observed: True
Bell measurement checks passed.
```

Inspect `counts` to see the individual frequencies. The seed makes sampling reproducible within a compatible execution environment; it is not a guarantee of identical draws across devices, backends, or releases. Dictionary iteration order is not basis-state order. Use explicit bitstring labels or sorted keys when presenting counts.

## 6. Compare Results Across Frameworks and Providers

Before comparing arrays or bitstrings, identify which logical qubit each bit or tensor axis represents. Another framework may assign qubit 0 a different significance, and provider strings may reflect physical mappings or classical-register conventions.

FlagQuantum's [release README](https://github.com/flagos-ai/FlagQuantum/blob/v0.3.1/README.md#qubit-ordering-qubit-0-is-the-most-significant-bit) records conventions for several frameworks and providers. Follow the relevant adapter documentation and apply any representation conversion once at the boundary. Avoid reversing a result that an adapter has already normalized.

Do not fix an array-order mismatch by swapping the arguments of a controlled gate: swapping `.cx(control, target)` changes the computation. The subset examples above concern **logical output selection**; they do not establish a provider's physical-qubit mapping or classical-register behavior.

## Common Interpretation Errors

| Error | Correct interpretation |
| --- | --- |
| Reading `100` as qubit 2 being 1 | In full-register FlagQuantum order, qubit 0 is 1. |
| Treating vector index 4 as qubit 4 | It labels a complete basis state; for three qubits it is `100`. |
| Reading `[0]` on a result tensor as qubit 0 | It selects the first batch entry in these examples. |
| Using `psi[k]` directly as a probability | Use the squared magnitude, `psi[k].abs().square()`. |
| Sorting a requested qubit list without changing result labels | `[0, 2]` and `[2, 0]` define different bit significance. |
| Dropping leading zeros from count keys | Preserve output width; `01` on `[2, 0]` describes two measured qubits. |
| Expecting every basis state to appear in counts | Counts can omit outcomes with zero observed frequency. |
| Treating an expectation value as a bitstring | Expectations are observable averages; see [Core Concepts](Core-Concepts). |

## Next Steps and References

- [Core Concepts](Core-Concepts): observables, execution results, and gradients.
- [Quick Start](Quick-Start): runnable circuit and training examples.
- [Wiki Directory](Wiki-Directory): the documentation structure.
- [Release output requests](https://github.com/flagos-ai/FlagQuantum/blob/v0.3.1/flagquantum/observables/__init__.py), [measurement implementation](https://github.com/flagos-ai/FlagQuantum/blob/v0.3.1/flagquantum/runtime/measurements.py), and [result accessors](https://github.com/flagos-ai/FlagQuantum/blob/v0.3.1/flagquantum/runtime/result.py).
- [Release capability catalog](https://github.com/flagos-ai/FlagQuantum/blob/v0.3.1/docs/generated/CAPABILITIES.md): output and execution support outside this local CPU example scope.
