"""Rank the published development candidates by F1 and audit sigmoid calibration."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.artifacts import frame_csv, json_bytes, read_json, training_frame_sha256
from src.calibrate import CALIBRATION_RECIPE, cross_fit_estimator, reliability_diagram, sigmoid_calibrator
from src.cross_validate import FOLDS_PATH, N_FOLDS, RESULTS_DIR, load_folds, training_with_folds
from src.data_contract import DATA_DIR, FEATURE_COLUMNS, PROJECT_ROOT, DataValidationError, write_new_files
from src.freeze_model import CLASS_MAPPING, load_frozen_model, runtime_versions, write_estimator_bundle
from src.metrics import probability_metrics
from src.policy import ContactPolicy, load_cost_scenario
from src.recall_blend import BLEND_CONFIGURATION, BLEND_NAME, RecallBlend
from src.recall_release import release_estimators
from src.tabpfn_study import sha256_of, threshold_summary
from src.train_data import load_train
from src.tune_classical import candidates
from src.tuning_data import alternatives, prepare_features, training_context


def f1_ranking(report):
    """Compare candidates at their own maximum-F1 threshold, without a recall floor."""
    rows = [{
        "name": row["name"], "family": row["family"],
        **{key: row["thresholds"]["max_f1"][key] for key in ("f1", "precision", "recall", "threshold")},
        "average_precision": row["average_precision"], "roc_auc": row["roc_auc"],
    } for row in report["configurations"]]
    if len(rows) != report["candidates"] + report["blends"] or len({r["name"] for r in rows}) != len(rows):
        raise DataValidationError("The development comparison is incomplete or contains duplicate candidates.")
    return pd.DataFrame(rows).sort_values(["f1", "precision", "name"], ascending=[False, False, True], ignore_index=True)


def use_sigmoid(mean_brier_change, raw_f1, calibrated_f1):
    return bool(mean_brier_change < 0 and calibrated_f1 >= raw_f1)


def audit_candidate(train, folds, name, build, raw_reference, output):
    print(f"Running five outer folds with five inner sigmoid folds for {name}.", flush=True)
    oof, paired = cross_fit_estimator(train, folds, build)
    labels = oof["y_true"].to_numpy()
    scores = {"raw": oof["p_baseline"].to_numpy(), "sigmoid": oof["p_churn"].to_numpy()}
    metrics = {key: {**probability_metrics(labels, values), "operating_point": threshold_summary(labels, values)["max_f1"]}
               for key, values in scores.items()}
    actual = metrics["raw"]["operating_point"]
    if (actual["confusion_matrix"] != raw_reference["confusion_matrix"]
            or not np.isclose(actual["threshold"], raw_reference["threshold"], rtol=1e-7, atol=1e-8)):
        raise DataValidationError(f"The raw refit for {name} did not reproduce its published F1 operating point.")
    delta = float(paired["brier_difference"].mean())
    adopted = use_sigmoid(delta, actual["f1"], metrics["sigmoid"]["operating_point"]["f1"])
    bins, image = reliability_diagram(oof, f"{name} | nested development folds")
    write_new_files({output / "paired_metrics.csv": frame_csv(paired), output / "reliability.csv": frame_csv(bins),
                     output / "reliability.png": image})
    return {
        "raw": metrics["raw"], "sigmoid": metrics["sigmoid"], "mean_outer_brier_raw": float(paired["baseline_brier"].mean()),
        "mean_outer_brier_sigmoid": float(paired["calibrated_brier"].mean()), "mean_paired_brier_change": delta,
        "adopted_score": "sigmoid" if adopted else "raw",
    }, scores


def pr_figure(labels, scores, point):
    precision, recall, _ = precision_recall_curve(labels, scores)
    fig = Figure(figsize=(7, 4.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(recall, precision, color="#164F80", label="Development precision–recall curve")
    ax.scatter(point["recall"], point["precision"], color="#A74619", s=65, zorder=3, label="Maximum F1")
    ax.axhline(np.mean(labels), linestyle=":", color="#6D747C", label="Development prevalence")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision", title="Outreach model on five development folds")
    ax.legend()
    image = BytesIO()
    fig.savefig(image, format="png", dpi=160)
    return image.getvalue()


def run_study(data_dir, folds_path, comparison_path, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. {output} already exists.")
    train = load_train(data_dir)
    folds = load_folds(train, folds_path)
    table, y, membership = training_with_folds(train, folds)
    raw = prepare_features(table)
    comparison = read_json(comparison_path)
    if (comparison["training_and_folds_sha256"] != training_context(train, membership)
            or comparison["customers"] != len(y) or comparison["positives"] != int(y.sum()) or comparison["folds"] != N_FOLDS):
        raise DataValidationError("The comparison and the verified training release or folds differ.")
    ranking = f1_ranking(comparison)
    screened_winner = ranking.iloc[0]["name"]
    specs = {item.name: item for item in candidates(raw, alternatives(raw))}
    if screened_winner != BLEND_NAME and screened_winner not in specs:
        raise DataValidationError(f"The winning configuration {screened_winner} needs a matching reviewed serving recipe.")
    recipes = {BLEND_NAME: lambda: RecallBlend(release_estimators(raw))}
    if screened_winner in specs:
        spec = specs[screened_winner]

        def build_screened_winner():
            steps = [("prepare", FunctionTransformer(prepare_features))]
            if spec.derived:
                steps.append(("derive", FunctionTransformer(alternatives)))
            return Pipeline([*steps, ("model", spec.build())])

        recipes = {screened_winner: build_screened_winner, **recipes}
    reference = {row["name"]: row["thresholds"]["max_f1"] for row in comparison["configurations"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="f1-study-") as temporary:
        stage = Path(temporary) / "release"
        results = stage / "results"
        audits, scores = {}, {}
        for name, build in recipes.items():
            audits[name], scores[name] = audit_candidate(train, folds, name, build, reference[name], results / name)
        def point_for(name):
            audit = audits[name]
            return audit[audit["adopted_score"]]["operating_point"]

        winner = sorted(recipes, key=lambda name: (-point_for(name)["f1"], -point_for(name)["precision"], name))[0]
        score_kind = audits[winner]["adopted_score"]
        point = point_for(winner)
        report = {
            "objective": "max_f1", "selection_rule": "Maximize pooled positive-class F1 over candidate and threshold. Break equal F1 by precision, then candidate name. For tied thresholds use higher precision, then higher threshold.",
            "scope": "Development selection on pooled outer folds. Outer validation labels never train the fitted sigmoid or its estimator. The same folds select the model and cutoff. A fresh independent cohort is required.",
            "screened_candidates": len(ranking), "screened_winner": screened_winner, "winner": winner,
            "customers": len(y), "positives": int(y.sum()), "outer_folds": N_FOLDS, "calibration_recipe_tested": CALIBRATION_RECIPE,
            "calibration_rule": "Use sigmoid only if mean paired outer-fold Brier decreases and pooled maximum F1 is at least as high as raw.",
            "comparison_sha256": sha256_of(comparison_path), "folds_sha256": sha256_of(folds_path),
            "training_and_folds_sha256": training_context(train, membership), "calibration": audits,
            "served_scores": score_kind, "operating_point": point,
        }
        write_new_files({results / "report.json": json_bytes(report), results / "f1_ranking.csv": frame_csv(ranking),
                         results / "precision_recall.png": pr_figure(y, scores[winner][score_kind], point)})
        estimator = recipes[winner]()
        if score_kind == "sigmoid":
            estimator = sigmoid_calibrator(estimator)
        estimator.fit(table.loc[:, list(FEATURE_COLUMNS)], y)
        configuration = BLEND_CONFIGURATION if winner == BLEND_NAME else {
            "model_name": specs[winner].family.lower().replace(" ", "_"), "candidate": winner,
        }
        decision = {
            "freeze_id": "freeze-v3", "class_mapping": CLASS_MAPPING, "positive_class": 1, "configuration": configuration,
            "calibration_recipe": CALIBRATION_RECIPE if score_kind == "sigmoid" else None,
            "policy": ContactPolicy("threshold", point["threshold"]).as_dict(), "cost_scenario": load_cost_scenario().as_dict(),
            "runtime_versions": runtime_versions(), "train_frame_sha256": training_frame_sha256(train),
            "split_manifest_sha256": sha256((data_dir / "splits.csv").read_bytes()).hexdigest(), "evaluation_scope": "training_oof",
            "development_selection": {"objective": "max_f1", "candidate": winner, "operating_point": point,
                                      "report_sha256": sha256_of(results / "report.json")},
        }
        manifest = write_estimator_bundle(stage / "model", estimator, decision)
        load_frozen_model(manifest)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--folds", type=Path, default=FOLDS_PATH)
    parser.add_argument("--comparison", type=Path, default=RESULTS_DIR / "joint-target-tuning.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / ".scratch" / "f1-study")
    args = parser.parse_args()
    try:
        report = run_study(args.data_dir, args.folds, args.comparison, args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"F1 study failed: {error}\n")
    print(f"Verified {report['winner']} ({report['served_scores']}) at F1 {report['operating_point']['f1']:.6f}.")


if __name__ == "__main__":
    main()
