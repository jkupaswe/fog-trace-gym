"""Unit tests for the MemFog backlog mirror (`docs/backlog.csv`) and `scripts/backlog_sync.py`."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from scripts.backlog_sync import (
    DEFAULT_BACKLOG_CSV,
    REQUIRED_COLUMNS,
    claim_item,
    complete_item,
    compute_objective_rollups,
    get_next_tasks,
    load_backlog,
    main,
    save_backlog,
    validate_backlog,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_backlog_csv_validates_and_matches_o1_o4_state() -> None:
    """Repo `docs/backlog.csv` must satisfy all 13 columns, hierarchy, and Stage 2B-2 statuses."""
    fieldnames, rows = load_backlog(DEFAULT_BACKLOG_CSV)
    assert tuple(fieldnames) == REQUIRED_COLUMNS
    assert validate_backlog(fieldnames, rows) == []

    by_id = {r["ID"]: r for r in rows}
    # Verify exact O1-O4 milestone states
    assert by_id["O1"]["Status"] == "In Progress"
    assert by_id["T1.1.1a"]["Status"] == "Done"
    assert by_id["T1.1.1b"]["Status"] == "Queued"
    assert by_id["T1.1.1b"]["Priority"] == "P1"
    assert by_id["F1.2"]["Status"] == "Done"
    assert by_id["P1.2.1"]["Status"] == "Done"
    assert by_id["T1.2.1a"]["Status"] == "Done"
    assert by_id["F1.3"]["Status"] == "In Progress"
    assert by_id["P1.3.1"]["Status"] == "Done"
    assert by_id["P1.3.2"]["Status"] == "Queued"
    for tid in ("T1.3.2a", "T1.3.2b", "T1.3.2c"):
        assert by_id[tid]["Parent_ID"] == "P1.3.2"
        assert by_id[tid]["Status"] == "Queued"
        assert by_id[tid]["Priority"] == "P0"

    assert by_id["O2"]["Status"] == "Queued"
    assert by_id["O3"]["Status"] == "Planned"
    assert by_id["O4"]["Status"] == "Planned"
    assert by_id["F4.1"]["Priority"] == "P1"
    assert by_id["F4.4"]["Priority"] == "P3"

    # Verify harness doc exists and covers R1-R8 and 6-step lifecycle
    harness_text = (REPO_ROOT / "docs" / "ANTIGRAVITY_HARNESS.md").read_text(encoding="utf-8")
    for token in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "Empirical Ledger", "6-Step Task Lifecycle"):
        assert token in harness_text


def test_next_prioritizes_p0_fogrepo_rlvr_tasks_first() -> None:
    _, rows = load_backlog(DEFAULT_BACKLOG_CSV)
    next_tasks = get_next_tasks(rows, limit=5)
    assert [t["ID"] for t in next_tasks[:3]] == ["T1.3.2a", "T1.3.2b", "T1.3.2c"]
    assert all(t["Priority"] == "P0" for t in next_tasks[:3])


def test_claim_bumps_parent_chain_and_persists(tmp_path: Path) -> None:
    copy_csv = tmp_path / "backlog.csv"
    shutil.copy2(DEFAULT_BACKLOG_CSV, copy_csv)

    rc = main(["--csv", str(copy_csv), "--claim", "T1.3.2a", "--owner", "Antigravity"])
    assert rc == 0

    fieldnames, rows = load_backlog(copy_csv)
    assert validate_backlog(fieldnames, rows) == []
    by_id = {r["ID"]: r for r in rows}
    assert by_id["T1.3.2a"]["Status"] == "In Progress"
    assert by_id["P1.3.2"]["Status"] == "In Progress"
    assert by_id["F1.3"]["Status"] == "In Progress"
    assert by_id["O1"]["Status"] == "In Progress"

    # Claiming an O2 task bumps P2.1.1 -> F2.1 -> O2
    changed = claim_item(rows, "T2.1.1a")
    assert set(changed) == {"T2.1.1a", "P2.1.1", "F2.1", "O2"}


def test_complete_records_artifact_and_auto_rolls_up_pbi_feature_objective(tmp_path: Path) -> None:
    copy_csv = tmp_path / "backlog.csv"
    shutil.copy2(DEFAULT_BACKLOG_CSV, copy_csv)

    # Complete all remaining O1 tasks and verify full cascade PBI -> Feature -> Objective
    assert main(["--csv", str(copy_csv), "--complete", "T1.1.1b", "--artifact", "abc111b"]) == 0
    _, rows = load_backlog(copy_csv)
    by_id = {r["ID"]: r for r in rows}
    assert by_id["T1.1.1b"]["Status"] == "Done"
    assert by_id["T1.1.1b"]["Commit_or_Artifact"] == "abc111b"
    assert by_id["P1.1.1"]["Status"] == "Done"
    assert by_id["F1.1"]["Status"] == "Done"
    assert by_id["O1"]["Status"] == "In Progress"  # F1.3 still In Progress

    for tid, sha in (("T1.3.2a", "sha_a"), ("T1.3.2b", "sha_b")):
        assert main(["--csv", str(copy_csv), "--complete", tid, "--artifact", sha]) == 0
    _, rows = load_backlog(copy_csv)
    by_id = {r["ID"]: r for r in rows}
    assert by_id["P1.3.2"]["Status"] == "In Progress"

    # Completing the final task of O1 rolls up P1.3.2 -> F1.3 -> O1!
    assert main(["--csv", str(copy_csv), "--complete", "T1.3.2c", "--artifact", "sha_c; runs/o1_final"]) == 0
    fieldnames, rows = load_backlog(copy_csv)
    assert validate_backlog(fieldnames, rows) == []
    by_id = {r["ID"]: r for r in rows}
    assert by_id["P1.3.2"]["Status"] == "Done"
    assert by_id["F1.3"]["Status"] == "Done"
    assert by_id["O1"]["Status"] == "Done"

    rollups = {r["objective"]: r for r in compute_objective_rollups(rows)}
    assert rollups["O1"]["pct_tasks_done"] == 100.0
    assert rollups["O1"]["tasks_done"] == rollups["O1"]["tasks_total"]


def test_validate_catches_duplicates_bad_parent_bad_status_and_inconsistent_done(tmp_path: Path) -> None:
    fieldnames, rows = load_backlog(DEFAULT_BACKLOG_CSV)

    # Duplicate ID
    dup_rows = [dict(r) for r in rows]
    dup_rows.append(dict(dup_rows[-1]))
    assert any("duplicate ID" in e for e in validate_backlog(fieldnames, dup_rows))

    # Bad status
    bad_status_rows = [dict(r) for r in rows]
    bad_status_rows[0]["Status"] = "Shipped"
    assert any("invalid Status" in e for e in validate_backlog(fieldnames, bad_status_rows))

    # Missing parent
    bad_parent_rows = [dict(r) for r in rows]
    for r in bad_parent_rows:
        if r["ID"] == "T1.3.2a":
            r["Parent_ID"] = "P9.9.9"
    assert any("does not exist" in e for e in validate_backlog(fieldnames, bad_parent_rows))

    # Parent marked Done while child is Queued
    inconsistent_rows = [dict(r) for r in rows]
    for r in inconsistent_rows:
        if r["ID"] == "P1.3.2":
            r["Status"] = "Done"
    assert any("non-Done children" in e for e in validate_backlog(fieldnames, inconsistent_rows))

    # Guard against directly completing parent with incomplete children
    with pytest.raises(ValueError, match="incomplete"):
        complete_item([dict(r) for r in rows], "P1.3.2", artifact="sha_bad")

    # CLI --validate exits non-zero on invalid CSV
    bad_csv = tmp_path / "bad.csv"
    save_backlog(bad_status_rows, bad_csv, fieldnames=fieldnames)
    assert main(["--csv", str(bad_csv), "--validate"]) == 1
