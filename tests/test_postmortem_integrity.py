"""Pytest integrity suite for `docs/FALSIFICATION_POSTMORTEM.md`, `README.md`, and secret hygiene."""

from __future__ import annotations

from pathlib import Path
import subprocess

from scripts.verify_postmortem_numbers import (
    REPO_ROOT,
    build_metric_assertions,
    main as verify_main,
    scan_tracked_files_for_secrets,
    verify_all,
)


def test_postmortem_and_readme_numbers_match_recorded_jsons() -> None:
    """Every headline metric in README.md and docs/FALSIFICATION_POSTMORTEM.md must match run JSONs."""
    report = verify_all(REPO_ROOT)
    assert report["numeric_failures"] == [], f"Numeric mismatches: {report['numeric_failures']}"
    assert report["doc_failures"] == [], f"Doc consistency failures: {report['doc_failures']}"
    assert report["secret_findings"] == [], f"Secret hygiene findings: {report['secret_findings']}"
    assert report["passed"] is True
    assert report["num_metric_assertions"] >= 80


def test_postmortem_cli_entrypoint_exits_zero() -> None:
    """CLI `scripts/verify_postmortem_numbers.py` must return exit code 0 cleanly."""
    assert verify_main() == 0


def test_secret_hygiene_catches_leaked_tokens_and_passes_repo(tmp_path: Path) -> None:
    """Secret scanner must pass clean repo and reject synthetic OpenRouter/Modal credentials."""
    scanned, findings = scan_tracked_files_for_secrets(REPO_ROOT)
    assert scanned > 50
    assert findings == []

    # Verify positive detection on a temporary dummy repo
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(fake_repo), check=True)
    leaky = fake_repo / "leak.txt"
    leaky.write_text("key=" + "sk-" + "or-v1-1234567890abcdef1234567890abcdef\n", encoding="utf-8")
    subprocess.run(["git", "add", "leak.txt"], cwd=str(fake_repo), check=True)
    _n, bad = scan_tracked_files_for_secrets(fake_repo)
    assert len(bad) >= 1
    assert any("openrouter" in f for f in bad)


def test_all_postmortem_required_sections_present() -> None:
    """Ensure `docs/FALSIFICATION_POSTMORTEM.md` contains all 6 required audit sections."""
    text = (REPO_ROOT / "docs" / "FALSIFICATION_POSTMORTEM.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. Executive Verdict",
        "## 2. Act I",
        "## 3. Act II",
        "## 4. Act III",
        "## 5. The Autoregressive KV Prefix-Cache Inequality",
        "## 6. Methodological Rules",
    ):
        assert heading in text, f"Missing required section heading: {heading}"
    assert len(build_metric_assertions()) >= 80
