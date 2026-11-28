# Project evidence

- [F1 selection and calibration study](f1-selection/report.json) records the serving decision, the two nested sigmoid experiments and their operating points. Each candidate directory contains paired fold metrics, reliability bin counts and the diagram.
- [F1 ranking](f1-selection/f1_ranking.csv) lists all 406 original candidates at their individual maximum-F1 cutoffs. [Historical search](joint-target-tuning.json) records the same candidates and additional precision and recall policies.
- [Training reproduction receipt](f1-reproduction.json) records the runtime and the maximum absolute refit score difference on all 5,634 development customers.
- [XGBoost sigmoid experiment](calibration/report.json) and [the one-time XGBoost holdout](test_metrics.json) document the baseline. The F1 winner requires a fresh independent evaluation cohort.
- [TabPFN study](tabpfn-3.5-study.json) and [EDA](eda/) provide the fifth-family experiment and descriptive training summaries.
