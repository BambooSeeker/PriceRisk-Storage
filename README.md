# PriceRisk-Storage

Research code and data for **Risk-aware battery storage trading with market impact: A probabilistic electricity price forecasting and optimisation framework**.

Peng Hou · Jiawei Zhu · Rongsen Jin · Yue Zhou
Corresponding author: Jiawei Zhu, Zhejiang University of Technology, 221125320018@zjut.edu.cn.

This study asks what risk control adds when a battery operator already anticipates the price response to large purchases and sales. The analysis uses French and Spanish day-ahead prices for 2023. It compares five forecasters, tests the value of dependence between hours, and separates average profit from losses on the least profitable days. Estimates of the price response are used to revalue fixed schedules.

## Obtain the release

[Release v1.1.0](https://github.com/BambooSeeker/PriceRisk-Storage/releases/tag/v1.1.0) provides the code, all 22 tables and all 12 figures. The downloader retrieves the unchanged [v1.0.0 research archive](https://github.com/BambooSeeker/PriceRisk-Storage/releases/tag/v1.0.0) and verifies its contents.

```bash
git clone https://github.com/BambooSeeker/PriceRisk-Storage.git
cd PriceRisk-Storage
git checkout v1.1.0
python -m venv .venv
# Activate .venv with the command appropriate for your operating system.
python -m pip install -r requirements-verify.txt
python download_research_archive.py
python reproduce.py --mode verify
```

Python 3.11 or 3.12 is recommended. Verification runs on a CPU and requires no API keys or access to the original workstation. Files are extracted under `data/` and `experiments/`. Outputs of new runs go under `reproduced/`.

## What verification reproduces

The CPU check compares 1,426 numerical entries in Tables 3–22 with their sources. It also checks the 1,251 archived files, the 12 embedded figures and the consistency of all 22 table exports.

| Output under `reproduced/` | Evidence |
|---|---|
| `risk_summary.csv` | 14,280 daily results for the five forecasting approaches and four risk weights |
| `dependence_summary.csv` | Price scores, profit CRPS for the fixed schedule and trading returns for the reoptimised schedules in Table 12 |
| `es_graph_schedule_changes.csv` | Hourly changes in Spain and their overlap with idle hours of the median-price reference schedule |
| `support_profit_contributions.csv` | Profit differences inside and outside the price–quota curve range, as discussed with Table 17 |
| `settled_tail_changes_eur_day.csv` | Risk-weight comparisons at 2 GW, including the interaction, lower-tail mean and paired intervals in Table 18 |
| `joint_summary.csv` | Profit and cost components for all 48 settings from 17,136 daily settlements |
| `normalised_attribution_summary.csv` and `price_windows.csv` | Paired monthly changes in attribution shares and leading history windows |
| `fig1/traceability.json` | Inputs, scenario matrices and accounting for Fig. 1 |
| `verify.json` | Verification counts and status |

The [exhibit index](OUTPUT_INDEX.md) links each table and figure to its sources. See [the figure guide](figures/README.md) for the example schedules and plotting instructions.

### Reading the portfolio results

Table 18 compares risk weights 0 and 0.5 on the same dates. Each policy has its own ordering of daily profit. Its lower-tail mean is the average over exactly the lowest 5% of probability mass, including a fractional observation at the boundary. This differs from the fifth percentile (P5). Paired seven-day calendar blocks preserve missing dates. Each resample uses the same blocks for every policy, recomputes the tail ranks and forms the difference. The 95% intervals are pointwise.

Across the 16 feedback settings, the change in mean profit was positive in nine and negative in seven. All 16 estimates of the change in lower-tail mean profit were positive, with 12 intervals above zero. The interaction subtracts the change in mean profit under price taking from that under feedback. Table 19 decomposes these changes for historical correlations and separate tree-based settlement.

## Replay fitted models

```bash
python -m pip install -r requirements-research.txt
python reproduce.py --mode replay
python code/abl_matched/verify_checkpoint_replay.py
```

The replay command checks all 24 monthly monotone GBT price-response models against the saved 2 GW schedules. The checkpoint script checks all 72 matched Graph checkpoints. The archive also contains 24 calibration-fit and 24 repaired-PatchTST checkpoints. Primary TFT, iTransformer, Chronos-2 LoRA and primary Graph runs are supplied as complete saved forecasts, monthly configurations and training code. Their original training checkpoints are not included in this release. The matched Graph checkpoint series is a separate controlled experiment.

Graph replay records the maximum absolute forecast difference and uses a cross-backend float32 tolerance of 0.001 EUR/MWh. The release validation found a maximum difference of 0.0001221 EUR/MWh across 72 checkpoints; observed-price values are checked separately at 1e-10. GBT replay differed by at most 7.11e-15 EUR/MWh. Published table values are checked at their printed precision.

## Refit or rerun experiments

The research environment supports the PyTorch forecasting and decision experiments. Chronos uses the separate GPU environment in `requirements-chronos.txt`. Its base model is obtained from [amazon/chronos-2](https://huggingface.co/amazon/chronos-2). Set `CHRONOS_MODEL_DIR` to the downloaded local snapshot containing `model.safetensors` and compare its hash with the original run manifest.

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

These stages use the released upstream inputs by default. A refitted forecasting experiment can be connected downstream by changing the explicit input-directory constants listed in `OUTPUT_INDEX.md`. The wrapper selects a new output directory and preserves the released numerical reference. Training and full-year optimisation are substantially longer than verification. Recorded seeds, monthly configurations and package versions accompany each frozen run. GPU refits can differ numerically from the archived forecasts.

`TFT` denotes the retained TFT-inspired gated recurrent quantile implementation. Primary Graph results, matched Graph ablations, repaired PatchTST and the joint numerical continuation have distinct directories. The published main comparison uses the repaired PatchTST outputs.

## Data and reuse

Processed inputs are accompanied by `DATA_SOURCES.md` and `reference/data_dictionary.json`. ERA5, hydrology and nuclear availability enter the regional mechanism analysis as described in the article. Source-specific rights and attribution remain applicable to these data. Author-written software is MIT-licensed. Upstream files and dependencies retain their original licences (`THIRD_PARTY_NOTICES.md`).

The repository contains the research materials for a manuscript prepared for submission. Publication metadata and a DOI will be added when available. Use `CITATION.cff` to cite this release. Issues can be reported through the repository's issue tracker.
