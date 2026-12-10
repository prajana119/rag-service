"""Quality gate: the eval set must meet thresholds on every change."""
from evals.run_eval import keywords_match, load_items, run_eval


def test_keywords_match():
    assert keywords_match("Up to 24 DAYS", ["24 days"])
    assert not keywords_match("none", ["24"])


def test_eval_set_is_well_formed():
    items = load_items()
    assert len(items) >= 25
    assert any(i["expected_source"] is None for i in items)
    assert all(i["expected_keywords"] for i in items if i["expected_source"])


def test_quality_thresholds(chain):
    report = run_eval(chain, load_items(), k=4)
    assert report["hit_rate@4"] >= 0.90, report["failures"]
    assert report["answer_accuracy"] >= 0.85, report["failures"]
    assert report["abstain_accuracy"] >= 0.80, report["failures"]
