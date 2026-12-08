# PriceRisk-Storage

Research code and data for **Risk-aware battery storage trading with market impact: A probabilistic electricity price forecasting and optimisation framework**.

Peng Hou · Jiawei Zhu · Rongsen Jin · Yue Zhou  
Corresponding author: Jiawei Zhu, Zhejiang University of Technology, 221125320018@zjut.edu.cn.

The study links probabilistic electricity price forecasts, cross-hour scenario dependence, storage risk preferences and portfolio price feedback in France and Spain. It evaluates five probabilistic forecasters, controlled model ablations, marginal-preserving dependence constructions, capacity-dependent price responses, joint risk–feedback effects and regional price attribution. The delivery-year evaluation is 2023; historical inputs and monthly split records accompany the results.

## Obtain the release

Code, environment specifications and the exhibit index are versioned in Git. Processed research inputs, forecasts, fitted models and detailed experiment outputs are distributed in the [v1.0.2 research release](https://github.com/BambooSeeker/PriceRisk-Storage/releases/tag/v1.0.2). The frozen data ZIP is hosted in the v1.0.0 release; the v1.0.2 code release points to that unchanged archive. The downloader verifies the archive and each extracted file with SHA-256.

```bash
git clone https://github.com/BambooSeeker/PriceRisk-Storage.git
cd PriceRisk-Storage
git checkout v1.0.2
python -m venv .venv
# Activate .venv with the command appropriate for your operating system.
python -m pip install -r requirements-verify.txt
python download_research_archive.py
python reproduce.py --mode verify
```

Python 3.11 or 3.12 is recommended. Verification runs on a CPU and requires no API keys or access to the original workstation. Files are extracted under `data/` and `experiments/`; outputs of new runs go under `reproduced/`.

## What verification reproduces

`reproduce.py --mode verify` checks the published file manifest, recomputes hourly forecast scores, reconciles all 20 numerical result tables with their source outputs and the manuscript's printed values, and reconstructs:

- all five-model risk summaries from realised daily profits;
- dependence-comparison means and lower-tail profit from daily outputs;
- joint risk–feedback summaries, settlement accounting and interaction contrasts;
- the repaired PatchTST scores from hourly predictions;
- additive predictive SHAP explanations.

The printed tables are in `reference/manuscript_tables.json`; flat numerical reference tables are in `reference/tables/`. `OUTPUT_INDEX.md` links each exhibit to its inputs and code. `reference/portability_changes.json` records original and released source digests. Data arrays and model weights preserve their archived bytes; machine-specific paths in metadata have been made portable.

## Replay fitted models

```bash
python -m pip install -r requirements-research.txt
python reproduce.py --mode replay
python code/abl_matched/verify_checkpoint_replay.py
```

The first command replays all 24 monthly monotone GBT price-response models against the saved 2 GW schedules. The second replays all 72 matched Graph checkpoints. The archive also contains 24 calibration-fit and 24 repaired-PatchTST checkpoints. Primary TFT, iTransformer, Chronos-2 LoRA and primary Graph runs are supplied as complete saved forecasts, monthly configurations and training code; their original training checkpoints are not included in this release. The matched Graph checkpoint series is a separate controlled experiment.

Graph replay records the maximum absolute forecast difference and uses a cross-backend float32 tolerance of 0.001 EUR/MWh. The release validation found a maximum difference of 0.0001221 EUR/MWh across 72 checkpoints; observed-price values are checked separately at 1e-10. GBT replay differed by at most 7.11e-15 EUR/MWh. Published table values are checked at their printed precision.

## Refit or rerun experiments

The research environment supports the PyTorch forecasting and decision experiments. Chronos uses the separate GPU environment in `requirements-chronos.txt`; its base model is obtained from [amazon/chronos-2](https://huggingface.co/amazon/chronos-2). Set `CHRONOS_MODEL_DIR` to the downloaded local snapshot containing `model.safetensors` and compare its hash with the original run manifest.

```bash
python run_stage.py tft --output reproduced/tft
python run_stage.py itransformer --output reproduced/itransformer
python run_stage.py patchtst --output reproduced/patchtst
python run_stage.py chronos --output reproduced/chronos
python run_stage.py graph --output reproduced/graph --save-checkpoints
python run_stage.py matched --output reproduced/matched
python run_stage.py dependence --output reproduced/dependence --workers 4
python run_stage.py joint --output reproduced/joint --workers 4
python run_stage.py response --output reproduced/response
```

These stages use the released upstream inputs by default. A refitted forecasting experiment can be connected downstream by changing the explicit input-directory constants listed in `OUTPUT_INDEX.md`. The wrapper selects a new output directory and preserves the released numerical reference. Training and full-year optimisation are substantially longer than verification; recorded seeds, monthly configurations and package versions accompany each frozen run. GPU refits can differ numerically from the archived forecasts.

`TFT` denotes the retained TFT-inspired gated recurrent quantile implementation. Primary Graph results, matched Graph ablations, repaired PatchTST and the joint numerical continuation have distinct directories. The published main comparison uses the repaired PatchTST outputs.

## Data and reuse

Processed inputs are accompanied by `DATA_SOURCES.md` and `reference/data_dictionary.json`. ERA5, hydrology and nuclear availability enter the regional mechanism analysis as described in the article. Source-specific rights and attribution remain applicable to these data. Author-written software is MIT-licensed; upstream files and dependencies retain their original licences (`THIRD_PARTY_NOTICES.md`).

The repository contains the research materials for a manuscript prepared for submission. Publication metadata and a DOI will be added when available. Use `CITATION.cff` to cite this release. Issues can be reported through the repository's issue tracker.

Version 1.0.2 records Git-normalised line-ending hashes for source CSV files; archived research bytes and numerical results are unchanged.
