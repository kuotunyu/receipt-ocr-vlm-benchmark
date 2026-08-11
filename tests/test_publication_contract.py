"""Guard the public repository surface against stale portfolio claims."""

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (REPO_ROOT / path).read_text(encoding="utf-8")


def test_readme_links_to_real_ci_and_versioned_release() -> None:
    pyproject = _read("pyproject.toml")
    version_match = re.search(r'^version = "([^"]+)"$', pyproject, flags=re.MULTILINE)
    assert version_match is not None
    version = version_match.group(1)
    readme = _read("README.md")

    assert "actions/workflows/tests.yml" in readme
    assert f"releases/tag/v{version}" in readme
    assert "v1.0.0" not in readme


def test_readme_uses_existing_entrypoints_and_paths() -> None:
    readme = _read("README.md")
    required_paths = (
        "scripts/run_pipeline.py",
        "scripts/run_eval.py",
        "scripts/export_official_results.py",
        "scripts/verify_complex_results.py",
        "src/pipeline_a/",
        "src/pipeline_b/",
        "results/official/",
        "results/complex_document/",
    )
    stale_paths = (
        "run_eval.py",
        "src/pipelines/traditional.py",
        "src/pipelines/vlm.py",
        "src/evaluator.py",
        "reports/",
        "docs/eval.md",
    )

    for path in required_paths:
        assert path in readme
        assert (REPO_ROOT / path).exists()
    for path in stale_paths:
        if path == "run_eval.py":
            assert "`run_eval.py`" not in readme
        else:
            assert path not in readme


def test_readme_local_links_resolve() -> None:
    readme = _read("README.md")
    local_links = re.findall(r"\[[^]]+\]\((?!https?://|mailto:)([^)#]+)(?:#[^)]+)?\)", readme)

    for target in local_links:
        assert (REPO_ROOT / target).exists(), f"README local link does not resolve: {target}"


def test_public_docs_do_not_reference_private_session_notes() -> None:
    public_docs = (
        "README.md",
        "EVAL_REPORT.md",
        "docs/DATA_COLLECTION_GUIDE.md",
    )
    for path in public_docs:
        assert "plan.md" not in _read(path), f"{path} references ignored private notes"
