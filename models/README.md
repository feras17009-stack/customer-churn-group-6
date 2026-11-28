# Model bundles

| Manifest | Model | Use |
|---|---|---|
| [outreach/freeze_manifest.json](outreach/freeze_manifest.json) | Random Forest | Default Streamlit and tutorial model. The F1-selected cutoff and calibration decision are in [decision.json](outreach/decision.json). |
| [freeze-v2/freeze_manifest.json](freeze-v2/freeze_manifest.json) | Random Forest + CatBoost | Earlier precision-at-recall policy, retained for the notebook and reproducibility. |
| [freeze_manifest.json](freeze_manifest.json) | Sigmoid-calibrated XGBoost | Baseline tied to the historical IBM holdout. |

Each manifest verifies the estimator, input schema and decision file by SHA-256 before deserialization. The two tested sigmoid alternatives raised mean Brier. The current bundle therefore keeps its original forest scores. [Selection and calibration measurements](../results/f1-selection/report.json)
