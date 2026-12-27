"""Engage the public v2 replay without shipping OCR or per-image predictions."""
import json

import pytest

from scripts import run_eval
from scripts.verify_receipt_scores import SCALAR_FIELDS, adjusted, check_rows, recalculate


def test_v2_replay_published_totals():
    runs = {(dataset, config): (denom, scores) for dataset, config, denom, scores in recalculate()}
    assert len(runs) == 16
    changed = {key: row for key, row in runs.items() if row[1]["exact"][0] != row[1]["exact"][1]}
    qwen = "pipeline_b_qwen3-vl-8b-local"
    nano = "pipeline_b_gpt-5.4-nano"
    assert changed == {
        ("synthetic", qwen): (315, {"exact": (306, 304), "fuzzy": (309, 307)}),
        ("synthetic", qwen + "_with_ocr_hint"): (315, {"exact": (309, 307), "fuzzy": (309, 307)}),
        ("sroie", qwen): (315, {"exact": (261, 255), "fuzzy": (268, 262)}),
        ("sroie", nano + "_with_ocr_hint"): (315, {"exact": (270, 264), "fuzzy": (279, 273)}),
        ("public_receipts", qwen): (35, {"exact": (25, 24), "fuzzy": (26, 25)}),
    }
    assert runs["sroie", nano][1]["exact"] == (270, 270)
    assert runs["synthetic", "pipeline_a_no_preprocess"][1]["exact"] == (304, 304)


def test_local_verification_distinguishes_valid_nulls_from_failed_records():
    scores = {field: {"exact": False, "fuzzy": False} for field in SCALAR_FIELDS}
    scores["buyer_tax_id"] = {"exact": True, "fuzzy": True}
    rows = [
        {"name": "a", "record": None, "scores": scores},
        {"name": "b", "record": {"buyer_tax_id": None}, "scores": scores},
    ]
    result = {"n": 2, "json_validity_rate": 0.5}
    for field in SCALAR_FIELDS:
        for kind in ("exact", "fuzzy"):
            result[f"{field}_{kind}"] = float(scores[field][kind])
    check_rows(rows, result, {"buyer_tax_id": 1})
    assert adjusted(result, {"buyer_tax_id": 1})["exact"] == (2, 1)
    with pytest.raises(ValueError, match="scores differ"):
        check_rows(rows, result, {})
    with pytest.raises(ValueError, match="duplicated"):
        check_rows([rows[0], rows[0]], result, {"buyer_tax_id": 1})
    for credits in ({"buyer_tax_id": -1}, {"buyer_tax_id": 2}, {"bad_field": 1}):
        with pytest.raises(ValueError):
            adjusted(result, credits)


def test_do_not_merge_old_or_incomplete_results(tmp_path):
    raw = tmp_path / "raw.json"
    summary = tmp_path / "summary.json"
    assert run_eval.load_v2_outputs(raw, summary) == ({}, {})
    raw.write_text('{"example":[]}', encoding="utf-8")
    with pytest.raises(ValueError):
        run_eval.load_v2_outputs(raw, summary)
    summary.write_text('{"example":{"n": 45}}', encoding="utf-8")
    with pytest.raises(ValueError):
        run_eval.load_v2_outputs(raw, summary)
    v2 = {"example": {"scalar_scoring_version": 2}}
    summary.write_text(json.dumps(v2), encoding="utf-8")
    assert run_eval.load_v2_outputs(raw, summary) == ({"example": []}, v2)


def test_readme_table_matches_v2_and_historical_reports_are_labelled():
    from scripts.verify_receipt_scores import PROJECT_ROOT

    lines = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    start = lines.index("| Configuration | 合成繁中 Avg Exact | SROIE Avg Exact |") + 2
    values = [line.replace("**", "").strip("|").split("|")[1:] for line in lines[start:start + 6]]
    table = list(recalculate())
    for col, dataset in enumerate(("synthetic", "sroie")):
        expected = [f"{metrics['exact'][1] / n:.3f}" for key, _, n, metrics in table if key == dataset]
        assert [row[col].strip() for row in values] == expected
    assert "評分 v1" in (PROJECT_ROOT / "EVAL_REPORT.md").read_text(encoding="utf-8")


def test_report_rejects_mixed_scoring_versions(tmp_path, monkeypatch):
    from scripts import make_report

    summary = tmp_path / "summary.json"
    summary.write_text('{"a": {}, "b": {"scalar_scoring_version": 2}}', encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["make_report.py", str(summary)])
    with pytest.raises(ValueError, match="混合版本"):
        make_report.main()
    assert not (tmp_path / "report_table.md").exists()


def test_item_rates_and_sroie_field_subsets_are_replayable():
    from scripts.verify_receipt_scores import audit

    runs = {(dataset, cfg): extra for dataset, cfg, _, _, extra in audit()}
    qwen = "pipeline_b_qwen3-vl-8b-local"
    assert runs["public_receipts", qwen] == {"precision": .8, "recall": .8, "f1": .8, "name_n": 3}
    assert runs["public_receipts", qwen + "_with_ocr_hint"]["f1"] == 1
    assert runs["synthetic", qwen]["precision"] == pytest.approx(.97037037)
    assert runs["synthetic", qwen + "_with_ocr_hint"]["precision"] == pytest.approx(.97222222)
    assert runs["synthetic", qwen]["name_n"] == 44
    assert runs["sroie", "pipeline_b_gpt-5.4-nano"] == {"nonempty": 136, "variable": 93}
    assert runs["sroie", "pipeline_b_gpt-5.4-nano_with_ocr_hint"] == {"nonempty": 138, "variable": 110}


def test_item_correction_rejects_inconsistent_counts():
    from scripts.verify_receipt_scores import corrected_items

    result = dict(n=5, json_validity_rate=.8, items_precision=1, items_recall=1, items_f1=1)
    for info in (dict(name_n=5, failed_empty=1), dict(name_n=3, failed_empty=2),
                 dict(name_n=3, failed_empty=0), dict(name_n=True, failed_empty=1)):
        with pytest.raises(ValueError):
            corrected_items(result, info)
