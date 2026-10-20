# Welcome to the FlagQuantum Wiki

**Build quantum circuits, simulate their behavior, and train quantum models with PyTorch.**

FlagQuantum is a PyTorch-first framework for differentiable quantum computing and quantum AI. It brings circuit construction, simulation, and parameter optimization into a shared workflow, with execution paths for local computing, selected distributed workloads, and supported external providers.

This Wiki helps you get started, understand the core concepts, and choose a workflow that fits your experiment.

[Project Repository](https://github.com/flagos-ai/FlagQuantum) · [Documentation](https://github.com/flagos-ai/FlagQuantum/tree/main/docs) · [Examples](https://github.com/flagos-ai/FlagQuantum/tree/main/examples) · [Capability Catalog](https://github.com/flagos-ai/FlagQuantum/blob/main/docs/generated/CAPABILITIES.md)

## Start Here

New to FlagQuantum? Follow this learning path:

1. **Install FlagQuantum.** Follow [Installation and Compatibility](https://github.com/flagos-ai/FlagQuantum/wiki/Installation-and-Compatibility) for platform-specific steps, version requirements, and verification.
2. **Run and train your first circuits.** Begin with [Quick Start](https://github.com/flagos-ai/FlagQuantum/wiki/Quick-Start), then follow [Training Parameterized Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Training-Parameterized-Circuits) for loss construction, PyTorch optimization, and final evaluation.
3. **Build and simulate circuits.** Follow [Building and Simulating Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Building-and-Simulating-Circuits) for common gates, local simulation, and result reading. Browse the [examples directory](https://github.com/flagos-ai/FlagQuantum/tree/main/examples) for more workflows.
4. **Choose an execution method.** Read [Choosing a Simulation Method](https://github.com/flagos-ai/FlagQuantum/wiki/Choosing-a-Simulation-Method) to compare statevector, MPS, and tensor-network workflows, then check the [capability catalog](https://github.com/flagos-ai/FlagQuantum/blob/main/docs/generated/CAPABILITIES.md) for workload-specific support.
5. **Combine classical and quantum layers.** Follow [Hybrid Classical-Quantum Models](https://github.com/flagos-ai/FlagQuantum/wiki/Hybrid-Classical-Quantum-Models) to build and jointly train a complete PyTorch predictor.
6. **Build on the fundamentals.** Read [Core Concepts](https://github.com/flagos-ai/FlagQuantum/wiki/Core-Concepts) to understand circuits, parameters, observables, results, and automatic differentiation.

**Qubit ordering:** FlagQuantum uses qubit 0 as the most-significant bit. Read [Qubit Ordering and Result Conventions](https://github.com/flagos-ai/FlagQuantum/wiki/Qubit-Ordering-and-Result-Conventions) before comparing results with another framework.

## What Can You Do with FlagQuantum?

| Goal | Starting point |
| --- | --- |
| Build and evaluate quantum circuits | [Building and Simulating Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Building-and-Simulating-Circuits) |
| Optimize parameterized quantum circuits | [Training Parameterized Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Training-Parameterized-Circuits) |
| Combine quantum circuits with classical models | [Hybrid Classical-Quantum Models](https://github.com/flagos-ai/FlagQuantum/wiki/Hybrid-Classical-Quantum-Models) |
| Compare statevector, MPS, and tensor-network simulation | [Choosing a Simulation Method](https://github.com/flagos-ai/FlagQuantum/wiki/Choosing-a-Simulation-Method) |
| Configure local CPU or accelerator execution | [Accelerator Setup](https://github.com/flagos-ai/FlagQuantum/wiki/Accelerator-Setup) |
| Explore distributed execution | [Distributed Simulation and Training](https://github.com/flagos-ai/FlagQuantum/wiki/Distributed-Simulation-and-Training) |
| Transform circuits or exchange them with other frameworks | [Circuit Compilation and Interoperability](https://github.com/flagos-ai/FlagQuantum/wiki/Circuit-Compilation-and-Interoperability) |
| Study noise and open-system dynamics | [Noise and Open-System Simulation](https://github.com/flagos-ai/FlagQuantum/wiki/Noise-and-Open-System-Simulation) |
| Explore quantum error correction | [Quantum Error Correction Experiments](https://github.com/flagos-ai/FlagQuantum/wiki/Quantum-Error-Correction-Experiments) |
| Evaluate circuits through external providers | [Cloud and Quantum Hardware Execution](https://github.com/flagos-ai/FlagQuantum/wiki/Cloud-and-Quantum-Hardware-Execution) |
| Compare device-model predictions with measurements | [QPU Digital Twins](https://github.com/flagos-ai/FlagQuantum/wiki/QPU-Digital-Twins) |

## Understand Support and Limitations

Support depends on the execution method, hardware, workload, and installed version. A capability demonstrated in one configuration does not establish support or scalability in every configuration.

The [Capability Catalog](https://github.com/flagos-ai/FlagQuantum/blob/main/docs/generated/CAPABILITIES.md) records maturity levels, supported execution paths, and known boundaries. Consult it before selecting an advanced workflow or interpreting a result.

The repository's main branch may describe features newer than your installed release. Check the [release notes](https://github.com/flagos-ai/FlagQuantum/releases) and use documentation matching your version.

## Wiki Directory

See the [Wiki Directory](https://github.com/flagos-ai/FlagQuantum/wiki/Wiki-Directory) for the documentation structure and page scope. [Quick Start](https://github.com/flagos-ai/FlagQuantum/wiki/Quick-Start), [Installation and Compatibility](https://github.com/flagos-ai/FlagQuantum/wiki/Installation-and-Compatibility), [Core Concepts](https://github.com/flagos-ai/FlagQuantum/wiki/Core-Concepts), [Qubit Ordering and Result Conventions](https://github.com/flagos-ai/FlagQuantum/wiki/Qubit-Ordering-and-Result-Conventions), [Building and Simulating Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Building-and-Simulating-Circuits), [Training Parameterized Circuits](https://github.com/flagos-ai/FlagQuantum/wiki/Training-Parameterized-Circuits), [Hybrid Classical-Quantum Models](https://github.com/flagos-ai/FlagQuantum/wiki/Hybrid-Classical-Quantum-Models), [Choosing a Simulation Method](https://github.com/flagos-ai/FlagQuantum/wiki/Choosing-a-Simulation-Method), [Accelerator Setup](https://github.com/flagos-ai/FlagQuantum/wiki/Accelerator-Setup), and [Distributed Simulation and Training](https://github.com/flagos-ai/FlagQuantum/wiki/Distributed-Simulation-and-Training) are available. [Circuit Compilation and Interoperability](https://github.com/flagos-ai/FlagQuantum/wiki/Circuit-Compilation-and-Interoperability) covers optimization, topology routing, and framework conversion. [Noise and Open-System Simulation](https://github.com/flagos-ai/FlagQuantum/wiki/Noise-and-Open-System-Simulation) covers channel noise, readout, trajectories, and continuous-time evolution. [Quantum Error Correction Experiments](https://github.com/flagos-ai/FlagQuantum/wiki/Quantum-Error-Correction-Experiments) covers syndrome extraction, decoding, and bounded correction workflows. [Cloud and Quantum Hardware Execution](https://github.com/flagos-ai/FlagQuantum/wiki/Cloud-and-Quantum-Hardware-Execution) covers provider setup, submission, recovery, and results. [QPU Digital Twins](https://github.com/flagos-ai/FlagQuantum/wiki/QPU-Digital-Twins) covers calibration-conditioned models and hardware validation. [Troubleshooting and FAQ](https://github.com/flagos-ai/FlagQuantum/wiki/Troubleshooting-and-FAQ) provides diagnostic scripts and common fixes. All guides in the initial Wiki directory are now published. The repository links above provide the current technical material.

## Reference and Reproducibility

Follow [Reproducibility and Benchmarks](https://github.com/flagos-ai/FlagQuantum/wiki/Reproducibility-and-Benchmarks) for environment manifests, repeatable experiments, maintained benchmark runners, and performance interpretation.

- [Runnable Examples](https://github.com/flagos-ai/FlagQuantum/tree/main/examples)
- [Repository Documentation](https://github.com/flagos-ai/FlagQuantum/tree/main/docs)
- [Architecture](https://github.com/flagos-ai/FlagQuantum/blob/main/ARCHITECTURE.md)
- [Capability Catalog](https://github.com/flagos-ai/FlagQuantum/blob/main/docs/generated/CAPABILITIES.md)

When reporting an experiment, record the package version or commit, dependencies, hardware, circuit, execution method, precision, random seeds, and relevant runtime settings. Distinguish simulator results from hardware measurements.

## Get Help and Contribute

If installation or execution fails, start with [Troubleshooting and FAQ](https://github.com/flagos-ai/FlagQuantum/wiki/Troubleshooting-and-FAQ). If the problem persists, [open an issue](https://github.com/flagos-ai/FlagQuantum/issues) with your FlagQuantum and PyTorch versions, operating system, hardware, a minimal reproducing example, and the complete error message. Remove credentials and other sensitive information before posting.

To set up a source environment, run tests, and prepare a contribution, follow [Development and Contribution Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Development-and-Contribution-Guide). For repository requirements, read the [Contribution Guide](https://github.com/flagos-ai/FlagQuantum/blob/main/CONTRIBUTING.md).

To write and maintain documentation, follow [Documentation Guide](https://github.com/flagos-ai/FlagQuantum/wiki/Documentation-Guide) for directory ownership, version labels, reusable templates, runnable-example checks, and publication review.
