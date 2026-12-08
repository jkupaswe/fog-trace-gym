#!/usr/bin/env python3
"""MemFog Backlog Mirror CLI (`docs/backlog.csv`).

Manages the repository mirror of Tab 2 (`Ambitious Swings Backlog`) and computes
Objective rollup counts matching Tab 3.

Subcommands / flags:
  --validate                          Verify schema, unique IDs, parent hierarchy, valid statuses,
                                      and print Objective rollup summary.
  --next [--limit N]                  List highest-priority `In Progress` / `Queued` tasks with
                                      their `Mental_Model` and `Verifiable_Acceptance_Gate`.
  --claim <ID> [--owner NAME]         Set `Status = In Progress` and bump `Queued`/`Planned`
                                      ancestors up to the Objective.
  --complete <ID> --artifact <PROOF>  Set `Status = Done`, record `Commit_or_Artifact`, and
                                      auto-roll up parent PBI/Feature/Objective rows when all
                                      direct children are `Done`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import csv
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKLOG_CSV = REPO_ROOT / "docs" / "backlog.csv"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "ID",
    "Objective",
    "Level",
    "Parent_ID",
    "Title",
    "Mental_Model (Plain-English Map)",
    "Thesis_Pillar_&_Gate",
    "Target_Repo_Paths",
    "Verifiable_Acceptance_Gate",
    "Priority",
    "Status",
    "Owner",
    "Commit_or_Artifact",
)

VALID_LEVELS: tuple[str, ...] = ("Objective", "Feature", "PBI", "Task")
EXPECTED_PARENT_LEVEL: dict[str, str | None] = {
    "Objective": None,
    "Feature": "Objective",
    "PBI": "Feature",
    "Task": "PBI",
}
ARCHIVED_FROZEN_STATUS: str = "Archived / Frozen (Falsified at Frontier Scale in Exp 2.3)"
VALID_STATUSES: tuple[str, ...] = (
    "Done",
    "In Progress",
    "Queued",
    "Planned",
    "Blocked",
    ARCHIVED_FROZEN_STATUS,
)
VALID_PRIORITIES: tuple[str, ...] = ("P0", "P1", "P2", "P3")
PRIORITY_RANK: dict[str, int] = {p: i for i, p in enumerate(VALID_PRIORITIES)}
NEXT_STATUS_RANK: dict[str, int] = {"In Progress": 0, "Queued": 1}


def load_backlog(csv_path: Path | str = DEFAULT_BACKLOG_CSV) -> tuple[list[str], list[dict[str, str]]]:
    """Read `docs/backlog.csv`, returning `(fieldnames, rows)`."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"Backlog CSV not found: {p}")
    with p.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        fieldnames = list(reader.fieldnames or [])
        rows = [{k: (v if v is not None else "") for k, v in row.items()} for row in reader]
    return fieldnames, rows


def save_backlog(
    rows: Sequence[dict[str, str]],
    csv_path: Path | str = DEFAULT_BACKLOG_CSV,
    *,
    fieldnames: Sequence[str] = REQUIRED_COLUMNS,
) -> Path:
    """Atomically write rows back to `docs/backlog.csv` with exact column order."""
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})
    os.replace(tmp, p)
    return p


def _norm_parent_id(raw: str | None) -> str:
    """Normalize root Parent_ID markers (`''` or `'-'`) to `''`."""
    val = (raw or "").strip()
    return "" if val in ("", "-") else val


def validate_backlog(
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, str]],
) -> list[str]:
    """Return a list of validation errors (empty list == valid)."""
    errors: list[str] = []
    if tuple(fieldnames) != REQUIRED_COLUMNS:
        errors.append(
            f"Column mismatch: expected {list(REQUIRED_COLUMNS)}, got {list(fieldnames)}"
        )
        return errors

    if not rows:
        errors.append("Backlog CSV contains zero rows")
        return errors

    by_id: dict[str, dict[str, str]] = {}
    children_map: dict[str, list[dict[str, str]]] = {}

    for idx, row in enumerate(rows, start=2):
        item_id = row.get("ID", "").strip()
        if not item_id:
            errors.append(f"Row {idx}: missing ID")
            continue
        if item_id in by_id:
            errors.append(f"Row {idx}: duplicate ID {item_id!r}")
            continue
        by_id[item_id] = row

        level = row.get("Level", "").strip()
        if level not in VALID_LEVELS:
            errors.append(f"Row {idx} ({item_id}): invalid Level {level!r}; expected {VALID_LEVELS}")

        status = row.get("Status", "").strip()
        if status not in VALID_STATUSES:
            errors.append(f"Row {idx} ({item_id}): invalid Status {status!r}; expected {VALID_STATUSES}")

        priority = row.get("Priority", "").strip()
        if priority not in VALID_PRIORITIES:
            errors.append(f"Row {idx} ({item_id}): invalid Priority {priority!r}; expected {VALID_PRIORITIES}")

        if not row.get("Title", "").strip():
            errors.append(f"Row {idx} ({item_id}): empty Title")

    # Hierarchy, Objective alignment, cycle check, and Done rollup consistency
    for idx, row in enumerate(rows, start=2):
        item_id = row.get("ID", "").strip()
        if not item_id or item_id not in by_id:
            continue
        level = row.get("Level", "").strip()
        parent_id = _norm_parent_id(row.get("Parent_ID", ""))
        objective = row.get("Objective", "").strip()

        expected_parent_level = EXPECTED_PARENT_LEVEL.get(level)
        if expected_parent_level is None:
            if parent_id:
                errors.append(f"Row {idx} ({item_id}): Objective must have empty/'-' Parent_ID, got {parent_id!r}")
            if objective != item_id:
                errors.append(f"Row {idx} ({item_id}): Objective column ({objective!r}) must match ID ({item_id!r})")
        else:
            if not parent_id:
                errors.append(f"Row {idx} ({item_id}): {level} requires Parent_ID")
            elif parent_id not in by_id:
                errors.append(f"Row {idx} ({item_id}): Parent_ID {parent_id!r} does not exist")
            else:
                parent_row = by_id[parent_id]
                parent_level = parent_row.get("Level", "").strip()
                if parent_level != expected_parent_level:
                    errors.append(
                        f"Row {idx} ({item_id}): {level} parent {parent_id!r} has Level={parent_level!r}, "
                        f"expected {expected_parent_level!r}"
                    )
                if objective != parent_row.get("Objective", "").strip():
                    errors.append(
                        f"Row {idx} ({item_id}): Objective {objective!r} disagrees with parent "
                        f"{parent_id!r} Objective {parent_row.get('Objective', '')!r}"
                    )
                children_map.setdefault(parent_id, []).append(row)

        # Cycle detection
        seen = {item_id}
        cur = parent_id
        while cur:
            if cur in seen:
                errors.append(f"Row {idx} ({item_id}): cycle detected in Parent_ID chain involving {cur!r}")
                break
            seen.add(cur)
            parent_obj = by_id.get(cur)
            cur = _norm_parent_id(parent_obj.get("Parent_ID", "")) if parent_obj else ""

    # Rollup integrity: a parent marked Done cannot have non-Done direct children
    for parent_id, kids in children_map.items():
        parent_status = by_id[parent_id].get("Status", "").strip()
        if parent_status == "Done":
            not_done = [k["ID"] for k in kids if k.get("Status", "").strip() != "Done"]
            if not_done:
                errors.append(
                    f"Parent {parent_id!r} is marked Done, but has non-Done children: {not_done}"
                )

    return errors


def compute_objective_rollups(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """Compute per-Objective item and task status counts matching Tab 3 rollups."""
    obj_order: list[str] = []
    obj_meta: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("Level", "").strip() == "Objective":
            oid = row["ID"].strip()
            obj_order.append(oid)
            obj_meta[oid] = row

    rollups: list[dict[str, Any]] = []
    for oid in obj_order:
        obj_rows = [r for r in rows if r.get("Objective", "").strip() == oid]
        tasks = [r for r in obj_rows if r.get("Level", "").strip() == "Task"]
        task_counts = Counter(r.get("Status", "").strip() for r in tasks)
        all_counts = Counter(r.get("Status", "").strip() for r in obj_rows if r.get("Level") != "Objective")
        total_tasks = len(tasks)
        done_tasks = task_counts.get("Done", 0)
        pct_done = (100.0 * done_tasks / total_tasks) if total_tasks > 0 else 0.0
        rollups.append(
            {
                "objective": oid,
                "title": obj_meta[oid].get("Title", ""),
                "priority": obj_meta[oid].get("Priority", ""),
                "status": obj_meta[oid].get("Status", ""),
                "tasks_total": total_tasks,
                "tasks_done": done_tasks,
                "tasks_in_progress": task_counts.get("In Progress", 0),
                "tasks_queued": task_counts.get("Queued", 0),
                "tasks_planned": task_counts.get("Planned", 0),
                "tasks_blocked": task_counts.get("Blocked", 0),
                "pct_tasks_done": pct_done,
                "child_items_total": sum(all_counts.values()),
                "child_items_done": all_counts.get("Done", 0),
                "child_items_in_progress": all_counts.get("In Progress", 0),
                "child_items_queued": all_counts.get("Queued", 0),
            }
        )
    return rollups


def format_rollup_table(rollups: Sequence[dict[str, Any]]) -> str:
    lines = [
        "| Objective | Priority | Status | Tasks Done | In Progress | Queued | Planned | Blocked | % Tasks Done |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tot_done = tot_ip = tot_q = tot_pl = tot_bl = tot_all = 0
    for r in rollups:
        tot_done += r["tasks_done"]
        tot_ip += r["tasks_in_progress"]
        tot_q += r["tasks_queued"]
        tot_pl += r["tasks_planned"]
        tot_bl += r["tasks_blocked"]
        tot_all += r["tasks_total"]
        lines.append(
            f"| {r['objective']} | {r['priority']} | {r['status']} | "
            f"{r['tasks_done']}/{r['tasks_total']} | {r['tasks_in_progress']} | "
            f"{r['tasks_queued']} | {r['tasks_planned']} | {r['tasks_blocked']} | "
            f"{r['pct_tasks_done']:.1f}% |"
        )
    tot_pct = (100.0 * tot_done / tot_all) if tot_all else 0.0
    lines.append(
        f"| **TOTAL** | — | — | **{tot_done}/{tot_all}** | **{tot_ip}** | "
        f"**{tot_q}** | **{tot_pl}** | **{tot_bl}** | **{tot_pct:.1f}%** |"
    )
    return "\n".join(lines)


def get_next_tasks(
    rows: Sequence[dict[str, str]],
    *,
    limit: int = 10,
    include_planned: bool = False,
) -> list[dict[str, str]]:
    """Return highest-priority actionable tasks (`In Progress` / `Queued`, optionally `Planned`)."""
    allowed = {"In Progress", "Queued"}
    if include_planned:
        allowed.add("Planned")

    candidates: list[tuple[tuple[int, int, int], dict[str, str]]] = []
    for idx, row in enumerate(rows):
        if row.get("Level", "").strip() != "Task":
            continue
        status = row.get("Status", "").strip()
        if status not in allowed:
            continue
        p_rank = PRIORITY_RANK.get(row.get("Priority", "").strip(), 99)
        s_rank = NEXT_STATUS_RANK.get(status, 2)
        candidates.append(((p_rank, s_rank, idx), row))

    candidates.sort(key=lambda pair: pair[0])
    return [row for _, row in candidates[: max(1, int(limit))]]


def format_next_tasks(tasks: Sequence[dict[str, str]]) -> str:
    if not tasks:
        return "No Queued or In Progress tasks found."
    out: list[str] = []
    for i, t in enumerate(tasks, start=1):
        out.append(
            f"{i}. [{t['Priority']} | {t['Status']}] {t['ID']} (parent={t['Parent_ID']}, {t['Objective']}): {t['Title']}\n"
            f"   Mental Model: {t['Mental_Model (Plain-English Map)']}\n"
            f"   Target Paths: {t['Target_Repo_Paths']}\n"
            f"   Acceptance Gate: {t['Verifiable_Acceptance_Gate']}"
        )
    return "\n".join(out)


def claim_item(
    rows: list[dict[str, str]],
    item_id: str,
    *,
    owner: str | None = None,
) -> list[str]:
    """Set `item_id` to `In Progress` and bump `Queued`/`Planned` ancestors to `In Progress`.

    Returns the list of IDs whose status changed.
    """
    by_id = {r["ID"].strip(): r for r in rows}
    target = by_id.get(item_id.strip())
    if target is None:
        raise KeyError(f"Backlog item {item_id!r} not found")
    if target["Status"].strip() == "Done":
        raise ValueError(f"Cannot claim {item_id!r}: item is already Done")

    changed: list[str] = []
    if target["Status"].strip() != "In Progress":
        target["Status"] = "In Progress"
        changed.append(target["ID"].strip())
    if owner:
        target["Owner"] = owner.strip()

    # Bump ancestor chain if Queued or Planned
    cur_parent = _norm_parent_id(target.get("Parent_ID", ""))
    while cur_parent and cur_parent in by_id:
        prow = by_id[cur_parent]
        if prow["Status"].strip() in ("Queued", "Planned"):
            prow["Status"] = "In Progress"
            changed.append(cur_parent)
        cur_parent = _norm_parent_id(prow.get("Parent_ID", ""))

    return changed


def complete_item(
    rows: list[dict[str, str]],
    item_id: str,
    *,
    artifact: str,
) -> tuple[list[str], list[str]]:
    """Mark `item_id` as `Done` with `artifact`, auto-rolling up completed parents.

    Returns `(rolled_up_done_ids, bumped_in_progress_ids)`.
    """
    proof = artifact.strip()
    if not proof:
        raise ValueError("--artifact must be a non-empty commit SHA or artifact path")

    by_id = {r["ID"].strip(): r for r in rows}
    target = by_id.get(item_id.strip())
    if target is None:
        raise KeyError(f"Backlog item {item_id!r} not found")

    # Refuse to mark a parent Done directly if any direct child is still not Done
    direct_children = [r for r in rows if _norm_parent_id(r.get("Parent_ID", "")) == item_id.strip()]
    incomplete_children = [c["ID"] for c in direct_children if c.get("Status", "").strip() != "Done"]
    if incomplete_children:
        raise ValueError(
            f"Cannot mark parent {item_id!r} Done while children are incomplete: {incomplete_children}"
        )

    target["Status"] = "Done"
    target["Commit_or_Artifact"] = proof

    rolled_up_done: list[str] = [target["ID"].strip()]
    bumped_in_progress: list[str] = []

    cur_parent = _norm_parent_id(target.get("Parent_ID", ""))
    while cur_parent and cur_parent in by_id:
        prow = by_id[cur_parent]
        siblings = [r for r in rows if _norm_parent_id(r.get("Parent_ID", "")) == cur_parent]
        if siblings and all(s.get("Status", "").strip() == "Done" for s in siblings):
            if prow.get("Status", "").strip() != "Done":
                prow["Status"] = "Done"
                prow["Commit_or_Artifact"] = proof
                rolled_up_done.append(cur_parent)
            elif not prow.get("Commit_or_Artifact", "").strip():
                prow["Commit_or_Artifact"] = proof
        elif prow.get("Status", "").strip() in ("Queued", "Planned"):
            prow["Status"] = "In Progress"
            bumped_in_progress.append(cur_parent)
        cur_parent = _norm_parent_id(prow.get("Parent_ID", ""))

    return rolled_up_done, bumped_in_progress


LEVEL_COMPLETION_ORDER: dict[str, int] = {
    "Task": 0,
    "PBI": 1,
    "Feature": 2,
    "Objective": 3,
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MemFog Backlog Mirror CLI (docs/backlog.csv)."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_BACKLOG_CSV,
        help="Path to backlog CSV (default: docs/backlog.csv)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--validate",
        action="store_true",
        help="Validate schema, unique IDs, parent hierarchy, statuses, and print Objective rollups.",
    )
    mode.add_argument(
        "--next",
        action="store_true",
        help="List highest-priority In Progress / Queued tasks with Mental Models & Acceptance Gates.",
    )
    mode.add_argument(
        "--claim",
        metavar="ID",
        nargs="+",
        action="extend",
        help="Claim one or more backlog item IDs (Status -> In Progress; bumps parent chain).",
    )
    mode.add_argument(
        "--complete",
        metavar="ID",
        nargs="+",
        action="extend",
        help="Mark one or more backlog item IDs as Done (requires --artifact; auto-rolls up completed parents).",
    )
    parser.add_argument(
        "--artifact",
        default="",
        help="Commit SHA and/or artifact path proof (required with --complete).",
    )
    parser.add_argument(
        "--owner",
        default=None,
        help="Optional Owner override when claiming an item.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum tasks shown by --next (default: 10).",
    )
    parser.add_argument(
        "--include-planned",
        action="store_true",
        help="Also show Planned tasks in --next.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    fieldnames, rows = load_backlog(args.csv)

    if args.validate:
        errors = validate_backlog(fieldnames, rows)
        if errors:
            print("BACKLOG VALIDATION FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        rollups = compute_objective_rollups(rows)
        print(f"Backlog OK: {len(rows)} rows across {len(rollups)} objectives ({args.csv})")
        print()
        print(format_rollup_table(rollups))
        return 0

    errors = validate_backlog(fieldnames, rows)
    if errors:
        print("Backlog CSV is invalid before operation:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.next:
        tasks = get_next_tasks(rows, limit=args.limit, include_planned=args.include_planned)
        print(format_next_tasks(tasks))
        return 0

    if args.claim:
        all_changed: list[str] = []
        seen_ids: set[str] = set()
        for raw_id in args.claim:
            item_id = raw_id.strip()
            if not item_id or item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            for cid in claim_item(rows, item_id, owner=args.owner):
                if cid not in all_changed:
                    all_changed.append(cid)
        save_backlog(rows, args.csv, fieldnames=fieldnames)
        print(f"Claimed {list(args.claim)} -> In Progress (updated: {all_changed})")
        return 0

    if args.complete:
        if not args.artifact.strip():
            parser.error("--complete requires --artifact <COMMIT_OR_PATH>")
        by_id = {r["ID"].strip(): r for r in rows}
        dedup_ids: list[str] = []
        for raw_id in args.complete:
            item_id = raw_id.strip()
            if item_id and item_id not in dedup_ids:
                dedup_ids.append(item_id)
        # Complete bottom-up (Task -> PBI -> Feature -> Objective) so parent rollups succeed cleanly
        ordered_ids = sorted(
            dedup_ids,
            key=lambda iid: LEVEL_COMPLETION_ORDER.get(
                (by_id.get(iid) or {}).get("Level", "").strip(), 99
            ),
        )
        all_rolled_done: list[str] = []
        all_bumped_ip: list[str] = []
        for item_id in ordered_ids:
            rolled_done, bumped_ip = complete_item(rows, item_id, artifact=args.artifact)
            for rid in rolled_done:
                if rid not in all_rolled_done:
                    all_rolled_done.append(rid)
            for bid in bumped_ip:
                if bid not in all_bumped_ip:
                    all_bumped_ip.append(bid)
        post_errors = validate_backlog(fieldnames, rows)
        if post_errors:
            print("Post-update validation failed:", file=sys.stderr)
            for err in post_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        save_backlog(rows, args.csv, fieldnames=fieldnames)
        print(
            f"Completed {ordered_ids} -> Done (artifact={args.artifact.strip()!r}; "
            f"rolled_up_done={all_rolled_done}; bumped_in_progress={all_bumped_ip})"
        )
        print()
        print(format_rollup_table(compute_objective_rollups(rows)))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
