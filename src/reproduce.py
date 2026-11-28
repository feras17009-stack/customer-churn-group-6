"""Reproduce the training-only run and execute the notebooks in fresh kernels."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

from src.artifacts import json_bytes, read_json, training_frame_sha256
from src.calibrate import build_calibrated, write_calibration
from src.compare_models import compare_models, load_selected_model
from src.cross_validate import CONFIGURATIONS, FOLDS_PATH, RESULTS_DIR, load_folds, load_oof, score_configuration, write_folds
from src.data_contract import DATA_DIR, FEATURE_COLUMNS, ID_COLUMN, PROJECT_ROOT, TARGET_COLUMN, DataValidationError, write_new_files
from src.f1_release import run_study
from src.freeze_model import APP_MANIFEST_PATH, MANIFEST_NAME, MANIFEST_PATH, load_frozen_model, runtime_versions
from src.policy import ContactPolicy, contact_decisions, load_cost_scenario
from src.preprocessing import churn_probabilities
from src.train_data import load_train


def _score_difference(expected, reproduced, name: str) -> float:
    if not np.allclose(expected, reproduced, rtol=1e-7, atol=1e-8):
        raise DataValidationError(f"Reproduced probabilities exceed the comparison tolerance for {name}.")
    return float(np.max(np.abs(np.asarray(expected) - np.asarray(reproduced))))


def verify_training_run(
    train: pd.DataFrame, folds: pd.DataFrame, results_dir: Path, manifest: Path, scratch_dir: Path,
) -> dict:
    frozen = load_frozen_model(manifest)
    selected = load_selected_model(train, results_dir / "selected_model.json")
    if frozen.decision["train_frame_sha256"] != training_frame_sha256(train) or frozen.decision["configuration"] != selected.as_dict():
        raise DataValidationError("Frozen model differs from the verified training frame or selected configuration.")
    maximum_differences = {}
    for config in CONFIGURATIONS:
        new_oof = score_configuration(train, folds, config, scratch_dir)
        if (results_dir / "oof" / f"{config.key}.csv").is_file():
            expected = load_oof(train, folds, config, results_dir)
            maximum_differences[config.key] = _score_difference(expected["p_churn"], new_oof["p_churn"], config.key)
    table, repeated_selection = compare_models(train, folds, scratch_dir)
    published_table = pd.read_csv(results_dir / "model_comparison.csv").set_index("configuration")
    numeric = table.set_index("configuration").select_dtypes("number")
    pd.testing.assert_frame_equal(numeric, published_table.loc[numeric.index, numeric.columns], rtol=1e-7, atol=1e-8)
    if repeated_selection["configuration"] != selected.as_dict():
        raise DataValidationError("The independent run selected a different configuration.")

    original_dir = results_dir / "calibration"
    original = read_json(original_dir / "report.json")
    scenario = load_cost_scenario()
    repeated = write_calibration(train, folds, selected, scenario, scratch_dir / "calibration")
    for filename in ("paired_metrics.csv", "reliability.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(original_dir / filename), pd.read_csv(scratch_dir / "calibration" / filename),
                                      rtol=1e-7, atol=1e-8)
    primary_policy = ContactPolicy.from_dict(original["policy_selection"]["policy"])
    reproduced_policy = ContactPolicy.from_dict(repeated["policy_selection"]["policy"])
    if (primary_policy != frozen.policy or scenario != frozen.scenario
        or original["policy_selection"]["method"] != repeated["policy_selection"]["method"]
        or primary_policy != reproduced_policy
        or original["operating_point"]["confusion_matrix"] != repeated["operating_point"]["confusion_matrix"]):
        raise DataValidationError("The independent run did not reproduce the frozen outreach policy and decisions.")
    if (original_dir / "oof.csv").is_file():
        old_oof = pd.read_csv(original_dir / "oof.csv", dtype={ID_COLUMN: str}, float_precision="round_trip")
        new_oof = pd.read_csv(scratch_dir / "calibration" / "oof.csv", dtype={ID_COLUMN: str}, float_precision="round_trip")
        if not old_oof[[ID_COLUMN, "fold", "y_true"]].equals(new_oof[[ID_COLUMN, "fold", "y_true"]]):
            raise DataValidationError("Reproduced calibration rows do not match the original training blocks.")
        maximum_differences["calibrated_oof"] = _score_difference(old_oof["p_churn"], new_oof["p_churn"], "calibrated OOF scores")

    features = train.loc[:, list(FEATURE_COLUMNS)]
    refit = build_calibrated(selected).fit(features, train[TARGET_COLUMN])
    maximum_differences["final_model_on_training"] = _score_difference(
        churn_probabilities(frozen.estimator, features), churn_probabilities(refit, features), "reloaded final model",
    )
    return {"configuration": selected.as_dict(), "max_absolute_probability_differences": maximum_differences, "runtime_versions": runtime_versions()}


def execute_notebook(path: Path, *, working_dir: Path = PROJECT_ROOT, data_dir: Path = DATA_DIR):
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(working_dir)}})
    return client.execute(env={**os.environ, "CHURN_NOTEBOOK_DATA": str(data_dir.resolve())})


def reproduce(output, train_file, *, notebooks_only=False, tutorial_only=False):
    if output.exists():
        raise FileExistsError(f"Choose a fresh directory. {output} already exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="churn-verification-") as temporary:
        stage = Path(temporary) / "run"
        data_dir = stage / "data"
        if not tutorial_only:
            write_new_files({data_dir / "train.csv": train_file.read_bytes(),
                             **{data_dir / name: (DATA_DIR / name).read_bytes() for name in ("train_manifest.json", "splits.csv")}})
            train = load_train(data_dir)
        if not notebooks_only and not tutorial_only:
            folds = write_folds(train, data_dir / "folds.csv")
            if not folds.equals(load_folds(train, FOLDS_PATH)):
                raise DataValidationError("Regenerated folds differ from the published membership.")
            print("Reproducing the eight baseline runs and XGBoost calibration.", flush=True)
            receipt = verify_training_run(train, folds, RESULTS_DIR, MANIFEST_PATH, stage / "baseline")
            final = run_study(data_dir, data_dir / "folds.csv", RESULTS_DIR / "joint-target-tuning.json", stage / "outreach")
            expected = read_json(RESULTS_DIR / "f1-selection" / "report.json")
            for key in ("winner", "served_scores", "comparison_sha256", "folds_sha256"):
                if final[key] != expected[key]:
                    raise DataValidationError(f"The published F1 study differs on {key}.")
            if final["operating_point"]["confusion_matrix"] != expected["operating_point"]["confusion_matrix"]:
                raise DataValidationError("The F1 release decisions differ from the published operating point.")
            for name in expected["calibration"]:
                _score_difference([expected["calibration"][name][k] for k in ("mean_outer_brier_raw", "mean_outer_brier_sigmoid")],
                                  [final["calibration"][name][k] for k in ("mean_outer_brier_raw", "mean_outer_brier_sigmoid")], name)
            trusted = load_frozen_model(APP_MANIFEST_PATH)
            refit = load_frozen_model(stage / "outreach" / "model" / MANIFEST_NAME)
            features = train.loc[:, list(FEATURE_COLUMNS)]
            first = churn_probabilities(trusted.estimator, features)
            second = churn_probabilities(refit.estimator, features)
            if not np.array_equal(contact_decisions(first, trusted.policy), contact_decisions(second, refit.policy)):
                raise DataValidationError("Refitted outreach decisions differ from the serving bundle.")
            receipt["outreach"] = {"candidate": final["winner"], "threshold": final["operating_point"]["threshold"],
                                   "max_absolute_score_difference": _score_difference(first, second, "outreach refit")}
            write_new_files({stage / "training_reproduction.json": json_bytes(receipt)})
        for filename in (("tutorial.ipynb",) if tutorial_only else ("eda.ipynb", "tutorial.ipynb")):
            completed = execute_notebook(PROJECT_ROOT / "notebooks" / filename, data_dir=data_dir)
            write_new_files({stage / filename: nbformat.writes(completed).encode("utf-8")})
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--notebooks-only", action="store_true")
    mode.add_argument("--tutorial-only", action="store_true", help="Run the serving tutorial using only committed files.")
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "train.csv")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        output = (args.output_dir or PROJECT_ROOT / ".scratch" / f"reproduction-{uuid4().hex[:12]}").resolve()
        reproduce(output, args.train_file, notebooks_only=args.notebooks_only, tutorial_only=args.tutorial_only)
    except (OSError, ValueError, AssertionError) as error:
        parser.exit(1, f"Reproduction failed: {error}\n")
    print(f"Saved independent verification to {output}.")


if __name__ == "__main__":
    main()
