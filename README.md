# Residual Growth Experiments

Reproduction code for:

> Ono, K. (2026). *The residual growth landscape: A 43-model survey of residual stream dynamics and a post-hoc intervention study*. Zenodo. [https://doi.org/10.5281/zenodo.19268775](https://doi.org/10.5281/zenodo.19268775)

All scripts run on Google Colab (single GPU, &le; 3B parameters in bf16).

## Scripts

| File | Description |
|---|---|
| `residual_survey_50.py` | Survey across ~50 models. Measures residual growth, activation magnitude, gradient sensitivity, and layer-pruning delta-PPL. |
| `layer_dropping_10.py` | Layer dropping experiment on 10 models. Skips the last N layers via forward hooks and measures PPL degradation at 0--50% drop rates. |
| `rescaling_10models.py` | Post-hoc residual rescaling (NormEq) on 10 models. Computes per-layer alphas for uniform residual norm growth and evaluates PPL on WikiText-2. |
| `residual_followup.py` | Follow-up experiments. Compares drop modes (last-k, middle-k, even, random) and branch rescaling targets (MLP, Attention, Both) across multiple datasets. |

## Requirements

```
transformers
accelerate
datasets
scipy
pandas  # residual_followup.py only
```

## Usage

Each script is a standalone Colab notebook. Open in Colab, set your `HF_TOKEN` in Colab Secrets, and run all cells. Results are saved as JSON/CSV and downloaded as a zip archive.

## Note

Residual growth values reported in the survey and intervention files were measured under different calibration setups. Overlapping models may have different absolute RG values across files; use within-experiment values for comparison.

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
