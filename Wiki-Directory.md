# Wiki Directory

This page defines the documentation structure for the FlagQuantum Wiki.

**Published:** [Home](https://github.com/flagos-ai/FlagQuantum/wiki), [Quick Start](https://github.com/flagos-ai/FlagQuantum/wiki/Quick-Start), [Installation and Compatibility](https://github.com/flagos-ai/FlagQuantum/wiki/Installation-and-Compatibility), [Core Concepts](https://github.com/flagos-ai/FlagQuantum/wiki/Core-Concepts), [Qubit Ordering and Result Conventions](https://github.com/flagos-ai/FlagQuantum/wiki/Qubit-Ordering-and-Result-Conventions), [Building and Simulating Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Building-and-Simulating-Circuits), [Training Parameterized Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Training-Parameterized-Circuits), [Hybrid Classical-Quantum Models](https://github.com/flagos-ai/FlagQuantum/wiki/Hybrid-Classical-Quantum-Models), [Choosing a Simulation Method](https://github.com/flagos-ai/FlagQuantum/wiki/Choosing-a-Simulation-Method), [Accelerator Setup](https://github.com/flagos-ai/FlagQuantum/wiki/Accelerator-Setup), [Distributed Simulation and Training](https://github.com/flagos-ai/FlagQuantum/wiki/Distributed-Simulation-and-Training), [Troubleshooting and FAQ](https://github.com/flagos-ai/FlagQuantum/wiki/Troubleshooting-and-FAQ), [Circuit Compilation and Interoperability](https://github.com/flagos-ai/FlagQuantum/wiki/Circuit-Compilation-and-Interoperability), [Noise and Open-System Simulation](https://github.com/flagos-ai/FlagQuantum/wiki/Noise-and-Open-System-Simulation), [Quantum Error Correction Experiments](https://github.com/flagos-ai/FlagQuantum/wiki/Quantum-Error-Correction-Experiments), [Cloud and Quantum Hardware Execution](https://github.com/flagos-ai/FlagQuantum/wiki/Cloud-and-Quantum-Hardware-Execution), [QPU Digital Twins](https://github.com/flagos-ai/FlagQuantum/wiki/QPU-Digital-Twins), [Reproducibility and Benchmarks](https://github.com/flagos-ai/FlagQuantum/wiki/Reproducibility-and-Benchmarks), [Development and Contribution Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Development-and-Contribution-Guide), [Documentation Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Documentation-Guide), and this directory. All guides in the initial directory are now published; maintain them alongside their versioned repository sources.

## Start Here

| Page | Scope |
| --- | --- |
| [Quick Start](https://github.com/flagos-ai/FlagQuantum/wiki/Quick-Start) — Published | Install FlagQuantum, run Bell-state and training examples, and interpret the expected outputs. |
| [Installation and Compatibility](https://github.com/flagos-ai/FlagQuantum/wiki/Installation-and-Compatibility) — Published | Python, PyTorch, operating systems, package versions, and accelerator environment requirements. |

Current resource: [README installation and training guide](https://github.com/flagos-ai/FlagQuantum#install-and-train-your-first-quantum-model).

## Fundamentals

| Page | Scope |
| --- | --- |
| [Core Concepts](https://github.com/flagos-ai/FlagQuantum/wiki/Core-Concepts) — Published | Circuits, parameters, observables, results, and differentiation. |
| [Qubit Ordering and Result Conventions](https://github.com/flagos-ai/FlagQuantum/wiki/Qubit-Ordering-and-Result-Conventions) — Published | Statevector indices, measurement bitstrings, and framework boundary conversions. |

Current resources: [Repository documentation](https://github.com/flagos-ai/FlagQuantum/tree/main/docs) and [README qubit ordering](https://github.com/flagos-ai/FlagQuantum#qubit-ordering-qubit-0-is-the-most-significant-bit).

## Tutorials

| Page | Scope |
| --- | --- |
| [Building and Simulating Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Building-and-Simulating-Circuits) — Published | Construct circuits and inspect execution outputs. |
| [Training Parameterized Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Training-Parameterized-Circuits) — Published | Define an objective and optimize circuit parameters with PyTorch. |
| [Hybrid Classical-Quantum Models](https://github.com/flagos-ai/FlagQuantum/wiki/Hybrid-Classical-Quantum-Models) — Published | Combine classical layers and quantum circuits. |

Current resource: [Runnable examples](https://github.com/flagos-ai/FlagQuantum/tree/main/examples).

## Execution

| Page | Scope |
| --- | --- |
| [Choosing a Simulation Method](https://github.com/flagos-ai/FlagQuantum/wiki/Choosing-a-Simulation-Method) — Published | Statevector, MPS, and tensor-network methods, resource needs, and limitations. |
| [Accelerator Setup](https://github.com/flagos-ai/FlagQuantum/wiki/Accelerator-Setup) — Published | Supported accelerator paths and environment-specific setup. |
| [Distributed Simulation and Training](https://github.com/flagos-ai/FlagQuantum/wiki/Distributed-Simulation-and-Training) — Published | Supported distributed workflows, launch requirements, and validation boundaries. |

Current resources: [Capability catalog](https://github.com/flagos-ai/FlagQuantum/blob/main/docs/generated/CAPABILITIES.md) and [repository documentation](https://github.com/flagos-ai/FlagQuantum/tree/main/docs).

## Advanced Topics

| Page | Scope |
| --- | --- |
| [Circuit Compilation and Interoperability](https://github.com/flagos-ai/FlagQuantum/wiki/Circuit-Compilation-and-Interoperability) — Published | Circuit transformations, target constraints, and supported framework adapters. |
| [Noise and Open-System Simulation](https://github.com/flagos-ai/FlagQuantum/wiki/Noise-and-Open-System-Simulation) — Published | Supported noise models, noisy execution methods, and Lindblad evolution. |
| [Quantum Error Correction Experiments](https://github.com/flagos-ai/FlagQuantum/wiki/Quantum-Error-Correction-Experiments) — Published | Supported local memory experiments, syndrome extraction, decoding, and correction. |
| [Cloud and Quantum Hardware Execution](https://github.com/flagos-ai/FlagQuantum/wiki/Cloud-and-Quantum-Hardware-Execution) — Published | Provider configuration, execution workflows, credentials, and provider-specific limits. |
| [QPU Digital Twins](https://github.com/flagos-ai/FlagQuantum/wiki/QPU-Digital-Twins) — Published | Calibration-conditioned predictions, measurement comparison, and evidence scope. |

Current resources: [Capability catalog](https://github.com/flagos-ai/FlagQuantum/blob/main/docs/generated/CAPABILITIES.md), [QEC documentation](https://github.com/flagos-ai/FlagQuantum/blob/main/flagquantum/qec/README.md), and [repository documentation](https://github.com/flagos-ai/FlagQuantum/tree/main/docs).

## Support and Contribution

| Page | Scope |
| --- | --- |
| [Troubleshooting and FAQ](https://github.com/flagos-ai/FlagQuantum/wiki/Troubleshooting-and-FAQ) — Published | Common installation and runtime problems, diagnostic steps, and fixes. |
| [Reproducibility and Benchmarks](https://github.com/flagos-ai/FlagQuantum/wiki/Reproducibility-and-Benchmarks) — Published | Reproduce experiments and interpret correctness, capacity, and performance evidence. |
| [Development and Contribution Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Development-and-Contribution-Guide) — Published | Development setup, project structure, extension guidance, and contribution workflow. |
| [Documentation Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Documentation-Guide) — Published | Page templates, version labels, source links, and documentation maintenance. |

Current resources: [Issues](https://github.com/flagos-ai/FlagQuantum/issues), [Contribution guide](https://github.com/flagos-ai/FlagQuantum/blob/main/CONTRIBUTING.md), and [Architecture](https://github.com/flagos-ai/FlagQuantum/blob/main/ARCHITECTURE.md).

## Recommended Writing Order

1. Quick Start — published
2. Installation and Compatibility — published
3. Fundamentals: Core Concepts; Qubit Ordering and Result Conventions — both published
4. Building and Simulating Circuits; Training Parameterized Circuits; Hybrid Classical-Quantum Models — published
5. Troubleshooting and FAQ — published
6. Choosing a Simulation Method; Accelerator Setup; Distributed Simulation and Training — published; Circuit Compilation and Interoperability; Noise and Open-System Simulation; Quantum Error Correction Experiments; Cloud and Quantum Hardware Execution; QPU Digital Twins — published; all listed advanced topics are now available
7. Reproducibility and Benchmarks; Development and Contribution Guide; Documentation Guide — published

## Page Template

Each practical guide should state:

- **Goal:** What the reader will accomplish.
- **Applicable version:** Package release or repository commit.
- **Requirements:** Dependencies, hardware, and provider access, if applicable.
- **Steps:** Complete instructions and runnable code.
- **Expected result:** Output and how to interpret it.
- **Limitations:** Supported scope and known restrictions.
- **Troubleshooting:** Common failures and recovery steps.
- **Sources:** Links to maintained repository documentation and executable examples.

Keep version-sensitive API reference and executable examples in the repository. Link to those sources from the Wiki to reduce duplicated maintenance. Mark experimental capabilities explicitly and link to their entry in the capability catalog.

For copyable templates, validation commands, and the maintenance workflow, see [Documentation Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Documentation-Guide).
