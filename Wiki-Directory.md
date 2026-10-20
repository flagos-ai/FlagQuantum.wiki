# Wiki Directory

This page defines the documentation structure for the FlagQuantum Wiki.

**Status:** All **21 guides** listed below are published. [Home](https://github.com/flagos-ai/FlagQuantum/wiki) provides the learning overview, and the sidebar links to every guide.

**Version baseline:** FlagQuantum **0.3.1**, commit [`5714b569cfc94e212b6d175eb7c87e1f36d8cf9d`](https://github.com/flagos-ai/FlagQuantum/tree/5714b569cfc94e212b6d175eb7c87e1f36d8cf9d). Each guide records its own validation scope. The [October 20, 2026 audit](https://github.com/flagos-ai/FlagQuantum/wiki/Documentation-Guide#wiki-audit-october-20-2026) records the original 19-guide audit; later guides record their additional validation on their own pages. Resource links to `main` below are current development references; use each guide's tagged sources for release behavior.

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
| [From Papers and Equations to FlagQuantum Code](https://github.com/flagos-ai/FlagQuantum/wiki/From-Papers-and-Equations-to-FlagQuantum-Code) — Published | Derive equations, map them to circuits and tensors, and validate values, gradients, and training against independent references. |

Current resources: [Repository documentation](https://github.com/flagos-ai/FlagQuantum/tree/main/docs) and [README qubit ordering](https://github.com/flagos-ai/FlagQuantum#qubit-ordering-qubit-0-is-the-most-significant-bit).

## Tutorials

| Page | Scope |
| --- | --- |
| [Building and Simulating Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Building-and-Simulating-Circuits) — Published | Construct circuits and inspect execution outputs. |
| [Training Parameterized Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Training-Parameterized-Circuits) — Published | Define an objective and optimize circuit parameters with PyTorch. |
| [Hybrid Classical-Quantum Models](https://github.com/flagos-ai/FlagQuantum/wiki/Hybrid-Classical-Quantum-Models) — Published | Combine classical layers and quantum circuits. |
| [Reproducing Molecular Hydrogen VQE](https://github.com/flagos-ai/FlagQuantum/wiki/Reproducing-Molecular-Hydrogen-VQE) — Published | O'Malley 2016: corrected source data, UCC derivation, 54-geometry scan, independent checks, training, and shot-based energy estimation. |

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

<a id="recommended-writing-order"></a>

## Recommended Reading Order

1. [Installation and Compatibility](https://github.com/flagos-ai/FlagQuantum/wiki/Installation-and-Compatibility), then [Quick Start](https://github.com/flagos-ai/FlagQuantum/wiki/Quick-Start).
2. [Core Concepts](https://github.com/flagos-ai/FlagQuantum/wiki/Core-Concepts), then [Qubit Ordering and Result Conventions](https://github.com/flagos-ai/FlagQuantum/wiki/Qubit-Ordering-and-Result-Conventions).
3. Read [From Papers and Equations to FlagQuantum Code](https://github.com/flagos-ai/FlagQuantum/wiki/From-Papers-and-Equations-to-FlagQuantum-Code) for the equation-to-implementation workflow, then [Building and Simulating Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Building-and-Simulating-Circuits), [Training Parameterized Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Training-Parameterized-Circuits), and [Hybrid Classical-Quantum Models](https://github.com/flagos-ai/FlagQuantum/wiki/Hybrid-Classical-Quantum-Models).
4. Follow [Reproducing Molecular Hydrogen VQE](https://github.com/flagos-ai/FlagQuantum/wiki/Reproducing-Molecular-Hydrogen-VQE) for a complete paper-to-code case study. Select an [execution guide](#execution) and [advanced topic](#advanced-topics) for your workload; check their requirements and limits first.
5. Use [Troubleshooting and FAQ](https://github.com/flagos-ai/FlagQuantum/wiki/Troubleshooting-and-FAQ) when blocked, and [Reproducibility and Benchmarks](https://github.com/flagos-ai/FlagQuantum/wiki/Reproducibility-and-Benchmarks) before reporting results.
6. Read [Development and Contribution Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Development-and-Contribution-Guide) and [Documentation Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Documentation-Guide) before contributing code or documentation.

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
