"""Unit tests for the audited 59-row MemFog backlog (`docs/backlog.csv`) and `scripts/backlog_sync.py`."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import shutil

import pytest

from scripts.backlog_sync import (
    ARCHIVED_FROZEN_STATUS,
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


def test_repo_backlog_csv_validates_and_matches_frozen_falsification_state() -> None:
    """Repo `docs/backlog.csv` must validate cleanly in its frozen post-Exp-2.3 closeout state."""
    fieldnames, rows = load_backlog(DEFAULT_BACKLOG_CSV)
    assert tuple(fieldnames) == REQUIRED_COLUMNS
    assert validate_backlog(fieldnames, rows) == []

    # 59 original rows + 8 completed Greenfield empirical records (E2: Exp 2.1 -> Exp 2.3) = 67 rows
    assert len(rows) == 67
    level_counts = Counter(r["Level"] for r in rows)
    assert level_counts == Counter({"Objective": 5, "Feature": 12, "PBI": 17, "Task": 33})

    by_id = {r["ID"]: r for r in rows}

    # Verify O1 hierarchy invariants (14 non-objective items, all P0 & Done)
    o1_children = [r for r in rows if r["Objective"] == "O1" and r["Level"] != "Objective"]
    assert len(o1_children) == 14
    assert all(r["Priority"] == "P0" and r["Status"] == "Done" for r in o1_children)
    assert by_id["O1"]["Status"] == "Done"

    # Verify E2 Greenfield Falsification Arc (Exp 2.1, 2.1b, 2.2, 2.2b, 2.3 all Done)
    assert by_id["E2"]["Status"] == "Done"
    for exp_id in ("Exp2.1", "Exp2.1b", "Exp2.2", "Exp2.2b", "Exp2.3"):
        assert by_id[exp_id]["Status"] == "Done"
        assert by_id[exp_id]["Objective"] == "E2"

    # Verify all remaining forward context-eviction / organ rows (O2-O4) are Archived / Frozen
    frozen_rows = [r for r in rows if r["Objective"] in ("O2", "O3", "O4")]
    assert len(frozen_rows) == 44
    assert all(r["Status"] == ARCHIVED_FROZEN_STATUS for r in frozen_rows)
    assert get_next_tasks(rows) == []

    assert by_id["F4.1"]["Priority"] == "P1"
    assert by_id["F4.4"]["Priority"] == "P3"

    # Explicit parent-child consistency check: no Done parent has any non-Done direct child
    for row in rows:
        if row["Status"] == "Done":
            kids = [c for c in rows if c["Parent_ID"] == row["ID"]]
            assert all(c["Status"] == "Done" for c in kids), (
                f"Done parent {row['ID']} has incomplete children: "
                f"{[c['ID'] for c in kids if c['Status'] != 'Done']}"
            )

    # Verify harness doc covers R1-R8, 6-step lifecycle, and locked 5000..5199 scale-up eval split
    harness_text = (REPO_ROOT / "docs" / "ANTIGRAVITY_HARNESS.md").read_text(encoding="utf-8")
    for token in (
        "R1",
        "R2",
        "R3",
        "R4",
        "R5",
        "R6",
        "R7",
        "R8",
        "5000..5199",
        "Scale-Up Unseen Eval",
        "Empirical Ledger",
        "6-Step Task Lifecycle",
    ):
        assert token in harness_text


def _make_o1_queued_copy(tmp_path: Path) -> Path:
    """Create a deterministic copy of docs/backlog.csv with P1.3.2, T1.1.1b & O2.F2.1 reset to Queued."""
    copy_csv = tmp_path / "backlog.csv"
    fieldnames, rows = load_backlog(DEFAULT_BACKLOG_CSV)
    for row in rows:
        if row["ID"] in ("O1", "F1.1", "P1.1.1", "F1.3"):
            row["Status"] = "In Progress"
        elif row["ID"] in ("T1.1.1b", "P1.3.2", "T1.3.2a", "T1.3.2b", "T1.3.2c"):
            row["Status"] = "Queued"
        elif row["ID"] in ("O2", "F2.1", "P2.1.1", "T2.1.1a"):
            row["Status"] = "Queued"
    save_backlog(rows, copy_csv, fieldnames=fieldnames)
    return copy_csv


def test_next_prioritizes_top_four_p0_o1_tasks_first(tmp_path: Path) -> None:
    copy_csv = _make_o1_queued_copy(tmp_path)
    _, rows = load_backlog(copy_csv)
    next_tasks = get_next_tasks(rows, limit=6)
    assert [t["ID"] for t in next_tasks[:4]] == ["T1.1.1b", "T1.3.2a", "T1.3.2b", "T1.3.2c"]
    assert all(t["Priority"] == "P0" for t in next_tasks[:4])


def test_claim_bumps_parent_chain_and_supports_multi_id(tmp_path: Path) -> None:
    copy_csv = _make_o1_queued_copy(tmp_path)

    rc = main(
        [
            "--csv",
            str(copy_csv),
            "--claim",
            "P1.3.2",
            "--claim",
            "T1.3.2a",
            "--claim",
            "T1.3.2b",
            "--claim",
            "T1.3.2c",
            "--claim",
            "T1.1.1b",
            "--owner",
            "Antigravity",
        ]
    )
    assert rc == 0

    fieldnames, rows = load_backlog(copy_csv)
    assert validate_backlog(fieldnames, rows) == []
    by_id = {r["ID"]: r for r in rows}
    for iid in ("P1.3.2", "T1.3.2a", "T1.3.2b", "T1.3.2c", "T1.1.1b", "F1.3", "O1"):
        assert by_id[iid]["Status"] == "In Progress"

    # Claiming an O2 task bumps P2.1.1 -> F2.1 -> O2
    changed = claim_item(rows, "T2.1.1a")
    assert set(changed) == {"T2.1.1a", "P2.1.1", "F2.1", "O2"}


def test_complete_records_artifact_and_auto_rolls_up_pbi_feature_objective(tmp_path: Path) -> None:
    copy_csv = _make_o1_queued_copy(tmp_path)

    # Multi-ID bottom-up completion (including parent P1.3.2 alongside its tasks) rolls up O1 -> Done
    assert (
        main(
            [
                "--csv",
                str(copy_csv),
                "--complete",
                "P1.3.2",
                "T1.3.2a",
                "T1.3.2b",
                "T1.3.2c",
                "T1.1.1b",
                "--artifact",
                "sha_o1; runs/stage2b2_p132_fog_rlvr",
            ]
        )
        == 0
    )
    fieldnames, rows = load_backlog(copy_csv)
    assert validate_backlog(fieldnames, rows) == []
    by_id = {r["ID"]: r for r in rows}
    for iid in ("T1.1.1b", "P1.1.1", "F1.1", "T1.3.2a", "T1.3.2b", "T1.3.2c", "P1.3.2", "F1.3", "O1"):
        assert by_id[iid]["Status"] == "Done"
        assert by_id[iid]["Commit_or_Artifact"] == "sha_o1; runs/stage2b2_p132_fog_rlvr"

    rollups = {r["objective"]: r for r in compute_objective_rollups(rows)}
    assert rollups["O1"]["pct_tasks_done"] == 100.0
    assert rollups["O1"]["tasks_done"] == rollups["O1"]["tasks_total"] == 7


def test_validate_catches_duplicates_bad_parent_bad_status_and_inconsistent_done(tmp_path: Path) -> None:
    copy_csv = _make_o1_queued_copy(tmp_path)
    fieldnames, rows = load_backlog(copy_csv)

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
