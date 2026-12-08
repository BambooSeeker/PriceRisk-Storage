# Third-party software and data

- The structural graph definition under `external/schreyer-v0.1.0/` is retained from [Understanding the European energy crisis through structural causal models](https://github.com/ulrich-oberhofer/Understanding-the-European-energy-crisis-through-structural-causal-models), release v0.1.0, source revision beginning `04bb8bb`. Its original MPL-2.0 licence files accompany the source. The article is [Schreyer et al., Nature Communications (2026)](https://doi.org/10.1038/s41467-026-75433-7).
- [Shapley Flow](https://github.com/nathanwang000/Shapley-Flow), installed as `shapflow==0.0.1`, and SHAP retain their upstream licences. The release imports these packages and includes the author-written regional/predictive analysis drivers.
- [qpth](https://github.com/locuslab/qpth), installed as `qpth==0.0.18`, provides the differentiable quadratic-programming primitive imported by the battery-loss module. Its upstream Apache-2.0 licence applies. The published model settings specify which loss terms are active.
- [Chronos-2](https://huggingface.co/amazon/chronos-2) base weights are Apache-2.0 licensed and obtained from their official model repository. Base weights are not redistributed in this research archive. The LoRA training configuration and original weight hash are included in the experiment manifest.
- PyTorch, Transformers, PEFT, XGBoost, scikit-learn, HiGHS, SciPy, CVXPY and the other pinned packages retain their respective licences.
- Data-source terms and attribution are listed separately in `DATA_SOURCES.md`.

The author-written implementation builds on the scientific methods cited in the article. This repository makes no endorsement claim on behalf of the original authors or data providers.
