<div align="center">

# CataST

### A Calibrate-Then-Adapt Continual Learning Framework for Streaming Spatio-Temporal Prediction

<p><em>Supplementary material for an anonymous AAAI submission</em></p>

</div>

## Introduction

Real-world streaming spatio-temporal data are non-stationary: node observations
change over time, while graph topology evolves as nodes are added or removed.
Although parameter-efficient continual methods preserve historical knowledge
by freezing a pretrained backbone, the features produced by that backbone can
become progressively misaligned with the current context. Direct adaptation
then forces a lightweight adapter to perform feature alignment and downstream
task adaptation at the same time.

CataST addresses this problem with a **calibrate-then-adapt** pipeline. Its key
motivation is that later-period spatio-temporal correlations substantially
overlap with those of the initial period while retaining period-specific and
node-dependent shifts. CataST therefore uses initial-period shared correlations
as priors, combines them with current observations to calibrate frozen features,
and performs heterogeneous downstream adaptation on the calibrated features.

This package contains the standalone training and evaluation implementation
used in the submitted experiments.

Specifically:

- An **Anchor-Based Shared Prior Representation Module** constructs a
  fixed-size set of anchors from the initial period to encode reusable
  spatio-temporal correlation priors.
- An **Anchor-Guided Spatio-Temporal Calibration Module** contextualizes the
  shared anchors with current observations and calibrates node features through
  bidirectional anchor-node interactions.
- An **Anchor-Conditioned Adaptation Module** performs heterogeneous,
  node-specific continual adaptation using an anchor-conditioned
  mixture-of-experts adapter.

Together, these modules provide a context-consistent feature basis before task
adaptation while maintaining constant-size adaptation parameter overhead.

## Datasets

The public experiments use the following streaming spatio-temporal datasets:

| Dataset | Description | Task |
|---|---|---|
| **PEMS03-Stream** | Streaming traffic data derived from PEMS03 | Traffic forecasting |
| **PEMS04-Stream** | Streaming traffic data derived from PEMS04 | Traffic forecasting |
| **Air-Stream** | Streaming air-quality monitoring data | Air-quality forecasting |

### Dataset Download

- **PEMS03-Stream** and **Air-Stream:** available from the [EAC repository](https://github.com/Onedean/EAC).
- **PEMS04-Stream:** available from the [TEAM repository](https://github.com/kvmduc/TEAM-topo-evo-traffic-forecasting).

The paper also reports results on one additional private dataset. Its raw data
cannot be redistributed and is therefore not included in this supplementary
package. No download address is provided for it.

Place the three public datasets under `data/` using the directory names
expected by the provided configurations:

```text
data/
|-- PEMS/       # PEMS03-Stream
|-- PEMS04/     # PEMS04-Stream
`-- AIR/        # AIR-Stream
```

Each dataset directory is expected to contain the raw observations, graph
files, and generated samples referenced by its configuration:

```text
<dataset>/
|-- RawData/
|-- FastData/
`-- graph/
```

The paths can be changed through `raw_data_path`, `save_data_path`, and
`graph_path` in the corresponding JSON file. Set `data_process` to `1` to
generate processed samples from the raw observations, and set it back to `0`
when reusing the generated samples. The included `data/` directories are empty
placeholders; raw datasets are not bundled with this package.

## Getting Started

### Installation

Create and activate the provided Conda environment:

```bash
conda env create -f environment.yaml
conda activate CataST
```

All commands below should be run from the root of the extracted supplementary
package.

### PEMS03-Stream

```bash
python -u main.py \
    --conf conf/CataST_PEMS.json \
    --gpuid 0 \
    --seed 42
```

### PEMS04-Stream

```bash
python -u main.py \
    --conf conf/CataST_PEMS04.json \
    --gpuid 0 \
    --seed 42
```

### Air-Stream

```bash
python -u main.py \
    --conf conf/CataST_AIR.json \
    --gpuid 0 \
    --seed 42
```

The `--gpuid` argument selects the CUDA device. Use `--gpuid -1` for CPU
execution. The `--seed` argument overrides the seed stored in the JSON file.
Logs and checkpoints are written to the dataset-specific directory configured
by `model_path`, normally `log/<dataset>/`.

The retained logs and checkpoints under `log/` provide reference outputs for
the supplied configurations. New runs are written to timestamped directories
under the corresponding dataset directory.

## Project Structure

```text
conf/                  Dataset-specific experiment configurations
data/                  Empty dataset-directory placeholders
log/                   Reference logs and checkpoints
src/
|-- model/             CataST and shared-prior initialization
|-- trainer/           Training, validation, and testing
`-- dataer/            Dataset wrappers
utils/                 Data conversion, metrics, logging, and checkpoints
environment.yaml       Conda environment specification
main.py                Main experiment entry point
```

## Acknowledgement

This supplementary implementation uses public datasets and research resources
released by the following open-source projects:

- [EAC](https://github.com/Onedean/EAC)
- [STBP](https://github.com/Aoyu-Liu/STBP)
- [TEAM](https://github.com/kvmduc/TEAM-topo-evo-traffic-forecasting)
