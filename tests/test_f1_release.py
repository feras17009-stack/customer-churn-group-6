import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.app import load_app_model, score_customer
from src.artifacts import read_json
from src.data_contract import FEATURE_COLUMNS, PROJECT_ROOT
from src.f1_release import f1_ranking, use_sigmoid
from src.tabpfn_study import sha256_of


def test_full_comparison_reproduces_published_f1_winner():
    results = PROJECT_ROOT / "results"
    path = results / "f1-selection" / "report.json"
    report = read_json(path)
    ranking = f1_ranking(read_json(results / "joint-target-tuning.json"))
    serving = load_app_model()
    state = serving.decision["development_selection"]
    assert tuple(serving.estimator.feature_names_in_) == FEATURE_COLUMNS
    assert len(ranking) == report["screened_candidates"] == 406
    assert state["report_sha256"] == sha256_of(path)
    assert ranking.iloc[0]["name"] == report["winner"] == state["candidate"]
    assert ranking.iloc[0]["recall"] < 0.80
    assert report["operating_point"]["f1"] == pytest.approx(ranking.iloc[0]["f1"])
    for name, audit in report["calibration"].items():
        assert (results / "f1-selection" / name / "reliability.png").is_file()
        conditional = use_sigmoid(audit["mean_paired_brier_change"], audit["raw"]["operating_point"]["f1"],
                                  audit["sigmoid"]["operating_point"]["f1"])
        assert conditional == (audit["adopted_score"] == "sigmoid")


@pytest.mark.parametrize(("delta", "new_f1", "expected"), [(0.01, 0.7, False), (0.0, 0.7, False),
                                                          (-0.01, 0.59, False), (-0.01, 0.6, True)])
def test_calibration_adoption(delta, new_f1, expected):
    assert use_sigmoid(delta, 0.6, new_f1) is expected


def test_tutorial_customer_matches_the_streamlit_form(monkeypatch):
    monkeypatch.delenv("CHURN_FREEZE_MANIFEST", raising=False)
    customer = read_json(PROJECT_ROOT / "notebooks" / "example_customer.json")
    expected, contact = score_customer(load_app_model(), customer)
    app = AppTest.from_file(str(PROJECT_ROOT / "src/app.py"), default_timeout=30).run()
    for key in ("PhoneService", "InternetService"):
        app.selectbox(key=key).set_value(customer[key])
    app.run()
    for widget in app.selectbox:
        widget.set_value(customer[widget.key])
    for widget in app.number_input:
        if customer[widget.key] is not None:
            widget.set_value(customer[widget.key])
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.metric[0].value == f"{expected:.1%}"
    assert bool(app.success) == contact and bool(app.info) != contact
    assert np.isfinite(expected)
