# Customer Churn Prediction Using Machine Learning

Samsung Innovation Campus · Project Crew · Group 6

The Streamlit app uses a Random Forest to flag IBM Telco customers for outreach. We selected the model and cutoff by **positive-class F1**, the harmonic mean of precision and recall. The app displays an educational churn risk score. Performance was measured on the same development folds used for selection. A new independent cohort is needed to confirm it. [Open the app](https://sic-group6-customer-churn.streamlit.app/) · [Word report and presentation](reports/)

## Model selection and calibration

Each of the 406 published candidates was ranked at its own best observed cutoff on five stratified out-of-fold blocks covering 5,634 customers and 1,495 churners. Ties on F1 use precision, then candidate name. Within a candidate the higher threshold breaks remaining ties. The earlier outreach experiments tracked business targets of 60% precision and 80% recall. We report both separately from the F1 selection rule.

| Development policy | Score cutoff | F1 | Precision | Recall | Customers flagged |
|---|---:|---:|---:|---:|---:|
| **Random Forest, maximum F1, served** | **32.2359%** | **0.6487** | **56.78%** | **75.65%** | **1,992** |
| 75% Random Forest and 25% CatBoost, maximum precision subject to recall >80% | 27.4381% | 0.6424 | 53.60% | 80.13% | 2,235 |

The served forest uses 300 trees, maximum depth 8, minimum leaf size 12 and 60% of features considered at a split. The unrounded cutoff identified 1,131 churners, flagged 861 customers who stayed and missed 364 churners. Its pooled AP was 0.6609 and ROC-AUC was 0.8457. The archived XGBoost holdout covers 1,409 different customers. It estimates only that baseline’s performance. [All 406 F1 ranks](results/f1-selection/f1_ranking.csv) · [Selection and nested calibration evidence](results/f1-selection/report.json) · [Precision–recall curve](results/f1-selection/precision_recall.png) · [XGBoost holdout](results/test_metrics.json)

For each outer fold we fit a sigmoid using five inner out-of-fold blocks within the outer training data, refit the base model there, and applied both score transformations to the same outer validation customers. The adoption rule requires a lower mean outer Brier and no loss of pooled maximum F1. Sigmoid raised mean Brier and lowered maximum F1 for both candidates. The serving bundle therefore uses raw forest scores.

| Model | Mean Brier before → after sigmoid | Pooled maximum F1 before → after |
|---|---:|---:|
| Random Forest | 0.13434 → 0.13543 | 0.64870 → 0.64795 |
| Random Forest + CatBoost | 0.13422 → 0.13541 | 0.64276 → 0.64242 |
| XGBoost baseline from the original protocol | 0.13387 → 0.13523 | See historical baseline report |

[Forest reliability diagram and bin counts](results/f1-selection/rf_raw_d8_l12_f0.6_None/) · [Blend reliability diagram and bin counts](results/f1-selection/blend_log_odds_124/) · [Baseline calibration](results/calibration/) · [scikit-learn calibration documentation](https://scikit-learn.org/1.7/modules/calibration.html)

## Run the published project from a fresh checkout

Use CPython **3.11.9** on Windows or Linux x86-64 and run the commands from the repository root. Create a virtual environment once. For Windows PowerShell, run the following.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For Linux, use the shell commands below.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
```

Then run the following on either system. These commands use the committed model, schema and aggregate tables. The tutorial and app can run before acquiring any customer records.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q tests
python -m src.freeze_model --verify --model-dir models/outreach
python -m src.reproduce --tutorial-only
python -m streamlit run src/app.py
```

Open the local URL printed by Streamlit. Use the tutorial’s fictional record to repeat its displayed score and decision. Press Ctrl+C to stop the local server. On Streamlit Community Cloud the entry point is `src/app.py` on `main` with Python 3.11. Each push and pull request also runs the suite, verifies the bundle and executes the serving tutorial on Ubuntu. [Tutorial](notebooks/tutorial.ipynb) · [Example customer](notebooks/example_customer.json) · [CI workflow](.github/workflows/ci.yml)

## Reproduce training in a separate directory

The data custodian regenerates the versioned, training-only release from the pinned IBM snapshot using the documented intake. Place the released `train.csv` at `../ibm-release/train.csv` relative to the checkout, or pass its actual location. Its SHA-256 is `03ab0632c9b240ebcbe2eae492ea81a934c5b4ab1c1d078b0f32044893e13865`. [IBM source and intake commands](data/README.md) · [Training manifest](data/train_manifest.json)

```sh
python -m src.reproduce --train-file ../ibm-release/train.csv
```

Every invocation creates a new directory under `.scratch/` and prints its location. The runner verifies the training bytes and customer membership, regenerates the five fold assignments there, refits the eight baselines and XGBoost calibration, and compares their aggregate results with the published tables. It reranks the 406 archived comparisons, refits the winning forest and the competing blend for the nested calibration audit, checks the final scores and contact decisions against the served bundle, and executes both notebooks in fresh kernels. The receipt is `training_reproduction.json`. An explicit `--output-dir` must name a new directory. The published fold, comparison and model files serve as read-only references throughout the run.

The 406-candidate ranking uses the published aggregate comparison. Regenerating the full historical hyperparameter and blend search is a separate research task and includes the licensed TabPFN-3.5 checkpoint. The serving and verification workflows use the ordinary project dependencies. [Historical search and change log](plan.md) · [All candidate results](results/joint-target-tuning.json) · [TabPFN-3.5 study](results/tabpfn-3.5-study.json)
