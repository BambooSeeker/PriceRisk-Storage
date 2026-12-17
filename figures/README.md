# Figure sources

Each PNG is the embedded manuscript figure. The corresponding PDFs under `vector/` retain the original drawing geometry. The plotting scripts use Times New Roman from a local font installation. For the optional drawing steps, install the verification packages and `matplotlib`, `reportlab` and `pymupdf`. The verification step does not require these plotting packages.

| Figures | Inputs and calculation |
|---|---|
| 1 | `source/Fig_01/source_data/` and the two archived ex-post examples in `regional_inputs/` |
| 2–3 | Editable scene definitions in `source/Figs_02_03/`. The four-hour illustration in Fig. 2 shows rank rearrangement. Fig. 3 describes the interaction contrast. |
| 4 | ENTSO-E weekly means, Natural Earth boundaries at 1:50 million scale and the regional price-node contributions in Table 21 |
| 5–7 | Paired local delivery hours in `source/Figs_05_07/` for 3–9 April 2023 |
| 8–9 | `reference/source-data/risk_daily_all_models.csv` at risk weight 0.5 for TFT, Chronos-2 LoRA and the primary graph forecaster |
| 10–11 | `capacity_response_summary.csv` in the DEC-04 results, using EPQC settlement |
| 12 | Spanish extreme-price days, grouped absolute contributions from `kernelshap_feature_groups.csv` in the MECH-03 results |

## Fig. 1

The French portfolio uses 2 GW and 2 GWh, Chronos-2 LoRA, risk weight 0.5, profit-CRPS selection, nonlinear scheduling and primary EPQC settlement. Its 349 daily profits average EUR 108,003.36. The time series show the specified hours within 19–25 June. The joint scenarios use 365 samples per day. Separate regional examples in panel A show contributions to fitted prices over 19–22 June UTC. Panel B uses the fitted models retained for attribution. Panel C compares the main graph forecast with observed hourly prices and shows the 349 portfolio profits.

Run `python code/reproduce/verify_fig1.py` after downloading the data archive. This regenerates the 11 CSVs in `reproduced/fig1/source_data/`, checks them against their released counterparts and replays the seven scenario matrices. The two archived regional input tables contain grouped flow contributions. The script verifies their additivity and observed prices. It records differences between the separate benchmark and attribution fits in `explained_target_check.csv`.

Run the drawing scripts in a scratch copy of their directories to write figures next to their inputs.

```bash
python figures/source/Fig_01/fig1_plot.py
python figures/source/Figs_02_03/plot_methods.py
python figures/source/Figs_05_07/plot_week.py
```

For the other figures the repository distributes finished artwork and numerical sources. Source-specific terms in [DATA_SOURCES.md](../DATA_SOURCES.md) apply. Natural Earth supplies public-domain boundaries.
