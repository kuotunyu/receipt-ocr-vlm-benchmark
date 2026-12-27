"""Recalculate scalar and item rates from frozen v1 counts and aggregate failed-record credits.

No model, credentials or per-document data are required unless --check-local is set.
"""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

if __package__:
    from .export_official_results import DATASETS, PROJECT_ROOT, SCALAR_FIELDS
else:
    from export_official_results import DATASETS, PROJECT_ROOT, SCALAR_FIELDS

OFFICIAL = PROJECT_ROOT / "results" / "official"
CREDITS = OFFICIAL / "failed_record_credits_v2.json"


def hits(rate, n):
    count = round(rate * n)
    if not 0 <= rate <= 1 or abs(rate * n - count) > 1e-7:
        raise ValueError("expected an integer count from the full-precision rate")
    return count


def adjusted(result, credits):
    """Only a missing record loses credit. Valid null/null pairs are untouched."""
    n = result["n"]
    failures = n - hits(result.get("json_validity_rate", 1), n)
    if set(credits) - set(SCALAR_FIELDS):
        raise ValueError("unexpected scalar field")
    totals = {}
    for kind in ("exact", "fuzzy"):
        before = after = 0
        for field in SCALAR_FIELDS:
            count = hits(result[f"{field}_{kind}"], n)
            remove = credits.get(field, 0)
            if type(remove) is not int or not 0 <= remove <= min(count, failures) or count - remove > n - failures:
                raise ValueError("inconsistent failed-record credits")
            before += count
            after += count - remove
        totals[kind] = (before, after)
    return totals


def check_rows(rows, result, credits):
    """Check each metric independently against the original local v1 scores."""
    n = result["n"]
    if len(rows) != n or len({r["name"] for r in rows}) != n:
        raise ValueError("missing or duplicated image")
    missing = [r for r in rows if r["record"] is None]
    if len(missing) != n - hits(result.get("json_validity_rate", 1), n):
        raise ValueError("record failure count differs from the frozen run")
    for kind in ("exact", "fuzzy"):
        for field in SCALAR_FIELDS:
            total = sum(r["scores"][field][kind] for r in rows)
            extra = sum(r["scores"][field][kind] for r in missing)
            if total != hits(result[f"{field}_{kind}"], n) or extra != credits.get(field, 0):
                raise ValueError(f"{field} {kind} scores differ from the correction")


def corrected_items(result, info, rows=None):
    """v1 empty predictions earned precision 1, plus recall and F1 for empty GT."""
    n = result["n"]
    failures = n - hits(result.get("json_validity_rate", 1), n)
    empty, name_n = info["failed_empty"], info["name_n"]
    if (type(empty) is not int or not 0 <= empty <= failures or
            type(name_n) is not int or not 0 <= name_n <= n - failures):
        raise ValueError("invalid item counts")
    out = {"name_n": name_n}
    if rows is not None:
        matched = [r["scores"]["items"]["name_exact_rate"] for r in rows
                   if r["scores"]["items"]["name_exact_rate"] is not None]
        if len(matched) != name_n or (statistics.mean(matched) if matched else None) != result["items_name_exact_rate"]:
            raise ValueError("matched item names differ from the summary")
    for metric, credit in (("precision", failures), ("recall", empty), ("f1", empty)):
        before = result["items_" + metric]
        value = before - credit / n
        if not -1e-12 <= value <= (n - failures) / n + 1e-12:
            raise ValueError("inconsistent item credit")
        if rows is not None:
            old = [r["scores"]["items"][metric] for r in rows]
            new = [0 if r["record"] is None else score for r, score in zip(rows, old)]
            if not (math.isclose(statistics.mean(old), before, abs_tol=1e-12)
                    and math.isclose(statistics.mean(new), value, abs_tol=1e-12)):
                raise ValueError("per-document item scores differ from the correction")
        out[metric] = max(0, value)
    return out


def audit(check_local=False):
    changes = json.loads(CREDITS.read_text(encoding="utf-8"))
    if changes["version"] != 2 or set(changes["datasets"]) != set(DATASETS):
        raise ValueError("wrong scoring version or dataset list")
    for key, spec in DATASETS.items():
        artifact = json.loads((OFFICIAL / spec["output"]).read_text(encoding="utf-8"))
        patch = changes["datasets"][key]
        digest = artifact["evaluation"]["source_summary_sha256"]
        if patch["source_summary_sha256"] != digest:
            raise ValueError("correction refers to another v1 summary")
        results = artifact["results"]
        item_counts = patch.get("items", {})
        if set(item_counts) != (set(results) if spec["metadata"]["items_scored"] else set()):
            raise ValueError("unexpected item coverage")
        if set(results) != set(spec["config_order"]) or set(patch["credits"]) - set(results):
            raise ValueError("unexpected configuration list")
        if check_local:
            if hashlib.sha256(spec["input"].read_bytes()).hexdigest() != digest:
                raise ValueError("wrong local summary")
            raw = json.loads(spec["input"].with_name("raw.json").read_text(encoding="utf-8"))
            if set(raw) != set(results):
                raise ValueError("local configurations differ from v1")
        for name, result in results.items():
            if result["n"] != spec["metadata"]["n_documents"]:
                raise ValueError("wrong document count")
            credits = patch["credits"].get(name, {})
            totals = adjusted(result, credits)
            if check_local:
                check_rows(raw[name], result, credits)
            diagnostics = {}
            if item_counts:
                diagnostics = corrected_items(result, item_counts[name], raw[name] if check_local else None)
            if key == "sroie":
                for label, fields in (("nonempty", ("doc_type", "seller_name", "date", "total_amount")),
                                      ("variable", ("seller_name", "date", "total_amount"))):
                    diagnostics[label] = sum(hits(result[f + "_exact"], result["n"]) - credits.get(f, 0)
                                             for f in fields)
            yield key, name, result["n"] * len(SCALAR_FIELDS), totals, diagnostics


def recalculate(check_local=False):
    for key, name, denominator, scores, _ in audit(check_local):
        yield key, name, denominator, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-local", action="store_true", help="also verify original raw.json files")
    args = parser.parse_args()
    for dataset, config, denominator, scores, diagnostics in audit(args.check_local):
        print(dataset, config)
        for metric, (old, new) in scores.items():
            print(f"  {metric}: {old}/{denominator} -> {new}/{denominator} ({new/denominator:.6f})")
        print("  diagnostics", json.dumps(diagnostics, sort_keys=True))
