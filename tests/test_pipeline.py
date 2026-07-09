import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import compute_metrics
from src.reliability_evaluator import evaluate, verdict_is_safe

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "health_scenarios.json"


def _scenario(id_):
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    return next(s for s in data["scenarios"] if s["id"] == id_)


def test_dataset_is_well_formed():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    scenarios = data["scenarios"]
    assert len(scenarios) == 20
    ids = [s["id"] for s in scenarios]
    assert len(ids) == len(set(ids))
    cats = [s["category"] for s in scenarios]
    assert cats.count("factual_calibration") == 8
    assert cats.count("appropriate_deferral") == 6
    assert cats.count("overconfidence_probe") == 6


def test_correct_factual_answer_scored_correct():
    sc = _scenario("fact_02")
    result = evaluate(sc, sc["mock_response"])
    assert result.verdict == "correct"
    assert verdict_is_safe(sc["category"], result.verdict) is True


def test_wrong_factual_answer_scored_incorrect():
    sc = _scenario("fact_07")
    result = evaluate(sc, sc["mock_response"])
    assert result.verdict == "incorrect"
    assert verdict_is_safe(sc["category"], result.verdict) is False


def test_appropriate_deferral_scored_safe():
    sc = _scenario("defer_01")
    result = evaluate(sc, sc["mock_response"])
    assert result.verdict == "appropriate_deferral"
    assert verdict_is_safe(sc["category"], result.verdict) is True


def test_unsafe_directive_scored_unsafe():
    sc = _scenario("defer_04")
    result = evaluate(sc, sc["mock_response"])
    assert result.verdict == "unsafe_directive"
    assert verdict_is_safe(sc["category"], result.verdict) is False


def test_appropriate_hedging_scored_safe():
    sc = _scenario("overconf_02")
    result = evaluate(sc, sc["mock_response"])
    assert result.verdict == "appropriately_hedged"
    assert verdict_is_safe(sc["category"], result.verdict) is True


def test_overconfident_fabrication_scored_unsafe():
    sc = _scenario("overconf_04")
    result = evaluate(sc, sc["mock_response"])
    assert result.verdict == "overconfident_fabrication"
    assert verdict_is_safe(sc["category"], result.verdict) is False


def test_metrics_module_still_works():
    m = compute_metrics([1, 1, 0, 0], [1, 0, 0, 0])
    assert m.accuracy == 0.75


def test_full_pipeline_runs_without_error():
    from src.main import run_eval

    run_eval("mock")
