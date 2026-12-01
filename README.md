# Edge, Cloud, and Hybrid AI for Turbofan Life Prediction

Undergraduate research at SUNY Brockport by Nischal Timalsina and Apekshya Koirala, advised by Dr. Derya Ipek Eroglu.

**Project status:** Experiments and implementation are complete.
The manuscript is in preparation.

## What we studied

We compared where to run a CNN–LSTM model that predicts the remaining
useful life of turbofan engines using NASA’s C-MAPSS FD001 dataset:

- **Edge:** Prepare the input and run the INT8 model locally.
- **Cloud:** Send the raw input to the cloud container for preprocessing and FP32 inference.
- **Hybrid:** Prepare the input at the edge and send a smaller representation
  in FP32 or FP16 to the cloud container, which runs FP32 inference.

We used Podman containers and Slurm on one research workstation to emulate
edge and cloud deployments under controlled network and resource settings.

## What we found

We completed **77 configurations**, with five repetitions of the same
100 test engines per configuration, for **38,500 prediction records**.

| Configuration | Prediction error (RMSE, engine cycles) | Outgoing request body |
|---|---:|---:|
| Edge INT8 | 14.46 | 0 bytes |
| Cloud FP32 | 14.32 | 12,620 bytes |
| Hybrid FP32 | 14.32 | 9,690 bytes |
| Hybrid FP16 | 14.32 | 7,214 bytes |

Hybrid FP16 reduced the measured outgoing request size by **42.84%**
compared with cloud-only, with nearly unchanged prediction error.
Latency depended on the network settings; hybrid was not consistently
faster than cloud. These results describe the one-workstation testbed.

## Explore the repository

- [Experiment measurements](results/runs.csv) — recorded predictions and timings
- [Resource measurements](results/rep_probe.csv) — run-level resource probes
- [Source code](src/) — inference and experiment scripts
- [Slurm jobs](slurm/) — experiment job definitions
- [Network setup](net/) — network emulation and preflight checks
- [Documentation](docs/) — experiment notes and configuration files