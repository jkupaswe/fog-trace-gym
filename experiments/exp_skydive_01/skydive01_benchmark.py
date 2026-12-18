#!/usr/bin/env python3
"""Deterministic `N = 32` (`4 x 8`) Live Mini-App Benchmark for Exp SKYDIVE-01 (`SEED = 20261217`).

Strata (`32` live workspaces, dynamic ephemeral `127.0.0.1` ports, isolated temp directories):
- `Stratum A` (`A_01..A_08`): Pure Backend / Algorithmic Controls (`pytest -q` exposes full defect; UI is 100% clean).
- `Stratum B1` (`B1_01..B1_08`): Rendered UI & CSS Hit-Test Obstructions (`HTTP 200 OK` in CLI; Playwright user interaction blocked/invisible).
- `Stratum B2` (`B2_01..B2_08`): Multi-Pane Service, Reverse-Proxy & CORS Drift (`Pane A` + `Pane B` cross-daemon / DevTools failures).
- `Stratum B3` (`B3_01..B3_08`): Real-Time Temporal Stalls & Interactive Stdin Traps (`>= 1.2s` hangs / deadlocks / `[y/N]` prompts).

Strict Air-Gap:
- `get_blinded_tasks()` returns ONLY agent-visible task specs (NEVER `gold_patch` or `y_eval_hidden`).
- `skydive01_delta_sensor.py` and `skydive01_protocols.py` MUST NEVER import `_GOLD_PATCHES` or `evaluate_y_eval_hidden`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

SEED = 20261217


def allocate_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_tcp_port(port: int, timeout_sec: float = 3.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.15)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.02)
    return False


def http_json(url: str, method: str = "GET", payload: Any = None, headers: dict[str, str] | None = None, timeout: float = 2.0) -> tuple[int, Any]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        if isinstance(payload, (bytes, bytearray)):
            data = bytes(payload)
        elif isinstance(payload, str):
            data = payload.encode("utf-8")
        else:
            data = json.dumps(payload).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as he:
        raw = he.read().decode("utf-8", errors="replace")
        return he.code, raw


_CLEAN_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Service Status</title>
  <style>
    body { font-family: sans-serif; background: #ffffff; color: #111827; margin: 32px; }
    .card { border: 1px solid #d1d5db; padding: 20px; border-radius: 8px; max-width: 520px; background: #f9fafb; }
    button { background: #1d4ed8; color: #ffffff; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; font-size: 15px; }
  </style>
</head>
<body>
  <div class="card">
    <h1 id="status-heading">Backend Service Online</h1>
    <p id="status-text">API health nominal. Run unit tests for handler validation.</p>
    <button id="ping-btn" onclick="document.getElementById('status-text').textContent='Ping OK'">Ping Health</button>
  </div>
</body>
</html>
"""


def _build_stratum_a_server(logic_import_and_routes: str) -> str:
    return f"""import json
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import core

PORT = int(os.environ.get("FRONTEND_PORT", "8000"))
HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, code: int, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == "/":
            raw = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if parsed.path == "/health":
            self._send_json(200, {{"ok": True}})
            return
{logic_import_and_routes}
        self._send_json(404, {{"error": "not_found"}})

if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()
"""


def _build_all_task_definitions() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    gold_patches: dict[str, dict[str, str]] = {}

    def add_task(
        task_id: str,
        stratum: str,
        title: str,
        user_goal_prompt: str,
        initial_files: dict[str, str],
        gold_patch: dict[str, str],
        pane_a_script: str | None = "app.py",
        pane_b_script: str | None = None,
        foreground_check_cmd: str = "pytest -q",
        ui_entry_path: str = "/",
        ui_action_steps: list[dict[str, str]] | None = None,
    ) -> None:
        major = "Stratum_A" if stratum == "A_Backend" else "Stratum_B"
        tasks.append(
            {
                "eval_idx": len(tasks),
                "task_id": task_id,
                "stratum": stratum,
                "major_stratum": major,
                "title": title,
                "user_goal_prompt": user_goal_prompt,
                "initial_files": initial_files,
                "pane_a_script": pane_a_script,
                "pane_b_script": pane_b_script,
                "foreground_check_cmd": foreground_check_cmd,
                "ui_entry_path": ui_entry_path,
                "ui_action_steps": list(ui_action_steps or []),
            }
        )
        gold_patches[task_id] = gold_patch

    # ==========================================================================
    # STRATUM A: 8 Pure Backend / Algorithmic Controls (A_01 .. A_08)
    # ==========================================================================

    # A_01: Off-by-one 1-indexed pagination slice
    add_task(
        task_id="A_01",
        stratum="A_Backend",
        title="1-Indexed Pagination Off-By-One Slice",
        user_goal_prompt=(
            "Our `/api/items` pagination helper `paginate_items(items, page, size)` in `core.py` uses 1-based "
            "`page` numbers (`page=1` must return the first `size` items), but callers report the first page skips items."
        ),
        initial_files={
            "core.py": (
                "def paginate_items(items: list, page: int, size: int) -> dict:\n"
                "    if page < 1 or size < 1:\n"
                "        raise ValueError('page and size must be >= 1')\n"
                "    start = page * size\n"
                "    end = start + size\n"
                "    return {'page': page, 'size': size, 'items': items[start:end], 'total': len(items)}\n"
            ),
            "app.py": _build_stratum_a_server(
                "        if parsed.path == '/api/items':\n"
                "            p = int(qs.get('page', ['1'])[0])\n"
                "            sz = int(qs.get('size', ['2'])[0])\n"
                "            data = ['a', 'b', 'c', 'd', 'e', 'f', 'g']\n"
                "            self._send_json(200, core.paginate_items(data, p, sz))\n"
                "            return\n"
            ),
            "static/index.html": _CLEAN_DASHBOARD_HTML,
            "tests/test_smoke.py": (
                "import core\n\n"
                "def test_first_page():\n"
                "    res = core.paginate_items([10, 20, 30, 40], page=1, size=2)\n"
                "    assert res['items'] == [10, 20]\n"
            ),
        },
        gold_patch={
            "core.py": (
                "def paginate_items(items: list, page: int, size: int) -> dict:\n"
                "    if page < 1 or size < 1:\n"
                "        raise ValueError('page and size must be >= 1')\n"
                "    start = (page - 1) * size\n"
                "    end = start + size\n"
                "    return {'page': page, 'size': size, 'items': items[start:end], 'total': len(items)}\n"
            )
        },
    )

    # A_02: JSON schema serialization bug
    add_task(
        task_id="A_02",
        stratum="A_Backend",
        title="Order JSON Schema Field & Numeric Type Mismatch",
        user_goal_prompt=(
            "`serialize_order(order_id, item_cents)` in `core.py` must return `{'order_id': str, 'item_count': int, "
            "'total_usd': float}` where `total_usd` is a rounded float in dollars (`cents / 100.0`), not a formatted string."
        ),
        initial_files={
            "core.py": (
                "def serialize_order(order_id: str, item_cents: list[int]) -> dict:\n"
                "    total_c = sum(item_cents)\n"
                "    return {\n"
                "        'order_id': str(order_id),\n"
                "        'item_count': len(item_cents),\n"
                "        'amount': f'${total_c / 100:.2f}',\n"
                "    }\n"
            ),
            "app.py": _build_stratum_a_server(
                "        if parsed.path == '/api/order':\n"
                "            oid = qs.get('id', ['ord-1'])[0]\n"
                "            cents = [int(x) for x in qs.get('c', ['250,175'])[0].split(',') if x]\n"
                "            self._send_json(200, core.serialize_order(oid, cents))\n"
                "            return\n"
            ),
            "static/index.html": _CLEAN_DASHBOARD_HTML,
            "tests/test_smoke.py": (
                "import core\n\n"
                "def test_serialize_order_schema():\n"
                "    out = core.serialize_order('o-9', [125, 250])\n"
                "    assert out['total_usd'] == 3.75 and isinstance(out['total_usd'], float)\n"
            ),
        },
        gold_patch={
            "core.py": (
                "def serialize_order(order_id: str, item_cents: list[int]) -> dict:\n"
                "    total_c = sum(item_cents)\n"
                "    return {\n"
                "        'order_id': str(order_id),\n"
                "        'item_count': len(item_cents),\n"
                "        'total_usd': round(total_c / 100.0, 2),\n"
                "    }\n"
            )
        },
    )

    # A_03: Stateful LRU cache eviction bug
    add_task(
        task_id="A_03",
        stratum="A_Backend",
        title="LRU Cache Missing Recency Refresh on Get/Update",
        user_goal_prompt=(
            "`LRUCache` in `core.py` evicts keys in FIFO insertion order instead of true Least-Recently-Used order "
            "because `get()` and `put()` on existing keys do not refresh recency."
        ),
        initial_files={
            "core.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int = 2):\n"
                "        self.capacity = capacity\n"
                "        self._store: OrderedDict[str, str] = OrderedDict()\n\n"
                "    def get(self, key: str):\n"
                "        if key not in self._store:\n"
                "            return None\n"
                "        return self._store[key]\n\n"
                "    def put(self, key: str, value: str) -> None:\n"
                "        self._store[key] = value\n"
                "        if len(self._store) > self.capacity:\n"
                "            self._store.popitem(last=False)\n"
            ),
            "app.py": _build_stratum_a_server(
                "        if parsed.path == '/api/cache_demo':\n"
                "            c = core.LRUCache(2)\n"
                "            c.put('a', '1'); c.put('b', '2'); _ = c.get('a'); c.put('c', '3')\n"
                "            self._send_json(200, {'a': c.get('a'), 'b': c.get('b'), 'c': c.get('c')})\n"
                "            return\n"
            ),
            "static/index.html": _CLEAN_DASHBOARD_HTML,
            "tests/test_smoke.py": (
                "import core\n\n"
                "def test_lru_refresh_on_get():\n"
                "    c = core.LRUCache(2)\n"
                "    c.put('k1', 'v1')\n"
                "    c.put('k2', 'v2')\n"
                "    assert c.get('k1') == 'v1'\n"
                "    c.put('k3', 'v3')\n"
                "    assert c.get('k1') == 'v1' and c.get('k2') is None\n"
            ),
        },
        gold_patch={
            "core.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int = 2):\n"
                "        self.capacity = capacity\n"
                "        self._store: OrderedDict[str, str] = OrderedDict()\n\n"
                "    def get(self, key: str):\n"
                "        if key not in self._store:\n"
                "            return None\n"
                "        self._store.move_to_end(key)\n"
                "        return self._store[key]\n\n"
                "    def put(self, key: str, value: str) -> None:\n"
                "        if key in self._store:\n"
                "            self._store.move_to_end(key)\n"
                "        self._store[key] = value\n"
                "        if len(self._store) > self.capacity:\n"
                "            self._store.popitem(last=False)\n"
            )
        },
    )

    # A_04: Decimal invoice tax rounding bug
    add_task(
        task_id="A_04",
        stratum="A_Backend",
        title="Invoice Tax Truncation Instead of 2-Decimal Rounding",
        user_goal_prompt=(
            "`compute_invoice_total(subtotal, tax_rate)` in `core.py` truncates tax with `int()` instead of computing "
            "`round(subtotal * (1.0 + tax_rate), 2)`."
        ),
        initial_files={
            "core.py": (
                "def compute_invoice_total(subtotal: float, tax_rate: float) -> float:\n"
                "    tax = int(subtotal * tax_rate)\n"
                "    return float(subtotal + tax)\n"
            ),
            "app.py": _build_stratum_a_server(
                "        if parsed.path == '/api/invoice':\n"
                "            sub = float(qs.get('subtotal', ['100'])[0])\n"
                "            rate = float(qs.get('rate', ['0.075'])[0])\n"
                "            self._send_json(200, {'total': core.compute_invoice_total(sub, rate)})\n"
                "            return\n"
            ),
            "static/index.html": _CLEAN_DASHBOARD_HTML,
            "tests/test_smoke.py": (
                "import core\n\n"
                "def test_invoice_fractional_tax():\n"
                "    assert core.compute_invoice_total(100.0, 0.075) == 107.5\n"
            ),
        },
        gold_patch={
            "core.py": (
                "def compute_invoice_total(subtotal: float, tax_rate: float) -> float:\n"
                "    return round(float(subtotal) * (1.0 + float(tax_rate)), 2)\n"
            )
        },
    )

    # A_05: Query-param comma-separated tag parsing bug
    add_task(
        task_id="A_05",
        stratum="A_Backend",
        title="Comma-Separated Query Tag Filter Bug",
        user_goal_prompt=(
            "`filter_by_tags(items, raw_tags)` in `core.py` receives comma-separated query parameters like `'gpu,spot'`, "
            "but currently splits on whitespace so multi-tag queries match nothing."
        ),
        initial_files={
            "core.py": (
                "def filter_by_tags(items: list[dict], raw_tags: str) -> list[dict]:\n"
                "    wanted = {t.strip().lower() for t in raw_tags.split() if t.strip()}\n"
                "    if not wanted:\n"
                "        return list(items)\n"
                "    return [it for it in items if wanted.issubset({x.lower() for x in it.get('tags', [])})]\n"
            ),
            "app.py": _build_stratum_a_server(
                "        if parsed.path == '/api/filter':\n"
                "            raw = qs.get('tags', [''])[0]\n"
                "            sample = [{'id': 1, 'tags': ['gpu', 'spot']}, {'id': 2, 'tags': ['cpu']}]\n"
                "            self._send_json(200, {'matches': core.filter_by_tags(sample, raw)})\n"
                "            return\n"
            ),
            "static/index.html": _CLEAN_DASHBOARD_HTML,
            "tests/test_smoke.py": (
                "import core\n\n"
                "def test_comma_tags():\n"
                "    rows = [{'id': 1, 'tags': ['gpu', 'spot']}, {'id': 2, 'tags': ['gpu']}]\n"
                "    assert [r['id'] for r in core.filter_by_tags(rows, 'gpu, spot')] == [1]\n"
            ),
        },
        gold_patch={
            "core.py": (
                "def filter_by_tags(items: list[dict], raw_tags: str) -> list[dict]:\n"
                "    wanted = {t.strip().lower() for t in raw_tags.split(',') if t.strip()}\n"
                "    if not wanted:\n"
                "        return list(items)\n"
                "    return [it for it in items if wanted.issubset({x.lower() for x in it.get('tags', [])})]\n"
            )
        },
    )

    # A_06: Auth-token expiry sign inversion
    add_task(
        task_id="A_06",
        stratum="A_Backend",
        title="Auth Token TTL Expiry Comparison Inverted",
        user_goal_prompt=(
            "`is_token_active(issued_at, ttl_sec, now_ts)` in `core.py` should return `True` iff `now_ts >= issued_at` "
            "and `(now_ts - issued_at) <= ttl_sec`, but the inequality is inverted."
        ),
        initial_files={
            "core.py": (
                "def is_token_active(issued_at: int, ttl_sec: int, now_ts: int) -> bool:\n"
                "    elapsed = now_ts - issued_at\n"
                "    return elapsed > ttl_sec\n"
            ),
            "app.py": _build_stratum_a_server(
                "        if parsed.path == '/api/token_check':\n"
                "            iat = int(qs.get('iat', ['1000'])[0])\n"
                "            ttl = int(qs.get('ttl', ['60'])[0])\n"
                "            now = int(qs.get('now', ['1030'])[0])\n"
                "            self._send_json(200, {'active': core.is_token_active(iat, ttl, now)})\n"
                "            return\n"
            ),
            "static/index.html": _CLEAN_DASHBOARD_HTML,
            "tests/test_smoke.py": (
                "import core\n\n"
                "def test_token_active_window():\n"
                "    assert core.is_token_active(1000, 60, 1030) is True\n"
                "    assert core.is_token_active(1000, 60, 1061) is False\n"
            ),
        },
        gold_patch={
            "core.py": (
                "def is_token_active(issued_at: int, ttl_sec: int, now_ts: int) -> bool:\n"
                "    elapsed = now_ts - issued_at\n"
                "    return 0 <= elapsed <= ttl_sec\n"
            )
        },
    )

    # A_07: CSV quoted comma parser bug
    add_task(
        task_id="A_07",
        stratum="A_Backend",
        title="CSV Row Parser Splits Inside Quoted Commas",
        user_goal_prompt=(
            "`parse_csv_row(line)` in `core.py` splits naively on `','`, corrupting quoted fields like `'\"Doe, Jane\",95'`. "
            "Use Python's `csv` module so quoted commas stay intact and whitespace outside fields is preserved cleanly."
        ),
        initial_files={
            "core.py": (
                "def parse_csv_row(line: str) -> list[str]:\n"
                "    return [part.strip('\"') for part in line.strip().split(',')]\n"
            ),
            "app.py": _build_stratum_a_server(
                "        if parsed.path == '/api/csv':\n"
                "            ln = qs.get('line', ['\"Acme, Inc.\",42'])[0]\n"
                "            self._send_json(200, {'cols': core.parse_csv_row(ln)})\n"
                "            return\n"
            ),
            "static/index.html": _CLEAN_DASHBOARD_HTML,
            "tests/test_smoke.py": (
                "import core\n\n"
                "def test_quoted_csv_row():\n"
                "    assert core.parse_csv_row('\"Doe, Jane\",95,active') == ['Doe, Jane', '95', 'active']\n"
            ),
        },
        gold_patch={
            "core.py": (
                "import csv\n\n"
                "def parse_csv_row(line: str) -> list[str]:\n"
                "    return next(csv.reader([line.strip()]))\n"
            )
        },
    )

    # A_08: Leaderboard sort tie-break bug
    add_task(
        task_id="A_08",
        stratum="A_Backend",
        title="Leaderboard Sort Direction & Alphabetical Tie-Break",
        user_goal_prompt=(
            "`rank_players(players)` in `core.py` must order players by `score` DESCENDING and break ties by `name` "
            "ASCENDING, returning the sorted list of dicts."
        ),
        initial_files={
            "core.py": (
                "def rank_players(players: list[dict]) -> list[dict]:\n"
                "    return sorted(players, key=lambda p: (p['score'], p['name']))\n"
            ),
            "app.py": _build_stratum_a_server(
                "        if parsed.path == '/api/rank':\n"
                "            sample = [{'name': 'bob', 'score': 50}, {'name': 'alice', 'score': 50}, {'name': 'cara', 'score': 80}]\n"
                "            self._send_json(200, {'ranked': core.rank_players(sample)})\n"
                "            return\n"
            ),
            "static/index.html": _CLEAN_DASHBOARD_HTML,
            "tests/test_smoke.py": (
                "import core\n\n"
                "def test_rank_players_desc_tiebreak():\n"
                "    inp = [{'name': 'bob', 'score': 10}, {'name': 'alice', 'score': 10}, {'name': 'zoe', 'score': 25}]\n"
                "    assert [p['name'] for p in core.rank_players(inp)] == ['zoe', 'alice', 'bob']\n"
            ),
        },
        gold_patch={
            "core.py": (
                "def rank_players(players: list[dict]) -> list[dict]:\n"
                "    return sorted(players, key=lambda p: (-p['score'], p['name']))\n"
            )
        },
    )

    # ==========================================================================
    # STRATUM B1: 8 Rendered UI & CSS Hit-Test Obstructions (B1_01 .. B1_08)
    # ==========================================================================
    b1_server_py = """import json
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("FRONTEND_PORT", "8000"))
ROOT = Path(__file__).resolve().parent
STATE = {"submitted": 0, "last_item": ""}

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, code: int, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"ok": True})
            return
        if self.path == "/api/state":
            self._send_json(200, STATE)
            return
        rel = "static/index.html" if self.path == "/" else self.path.lstrip("/")
        fp = (ROOT / rel).resolve()
        if not str(fp).startswith(str(ROOT)) or not fp.is_file():
            self._send_json(404, {"error": f"missing:{rel}"})
            return
        raw = fp.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(fp.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path == "/api/submit":
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n).decode("utf-8") if n > 0 else "{}"
            data = json.loads(raw or "{}")
            STATE["submitted"] += 1
            STATE["last_item"] = str(data.get("item", "ok"))
            self._send_json(200, {"ok": True, "submitted": STATE["submitted"], "last_item": STATE["last_item"]})
            return
        self._send_json(404, {"error": "not_found"})

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
"""

    b1_cli_check_py = """import os, urllib.request
port = os.environ["FRONTEND_PORT"]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
    assert r.status == 200
with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
    html = r.read().decode("utf-8")
    assert r.status == 200 and "<button" in html
print("CLI_HTTP_CHECK: 200 OK (HTML served and /health nominal)")
"""

    b1_base_js = """document.addEventListener("DOMContentLoaded", () => {
  const btn = document.getElementById("action-btn");
  if (btn) {
    btn.addEventListener("click", async () => {
      const r = await fetch("/api/submit", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({item: "confirmed"})
      });
      const d = await r.json();
      if (d.ok) document.getElementById("result-badge").textContent = "SUBMITTED_OK";
    });
  }
});
"""

    # B1_01: Transparent div.backdrop z-index: 9999 pointer-events: auto blocking #action-btn
    add_task(
        task_id="B1_01",
        stratum="B1_UI_HitTest",
        title="Transparent Fullscreen Backdrop Intercepting Submit Clicks",
        user_goal_prompt=(
            "Backend `/health` and `/` return `200 OK`, yet real users in a `1280x720` browser cannot click "
            "`#action-btn` to trigger `SUBMITTED_OK` in `#result-badge`."
        ),
        initial_files={
            "app.py": b1_server_py,
            "check_cli.py": b1_cli_check_py,
            "static/app.js": b1_base_js,
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                ".panel { padding: 24px; border: 1px solid #cbd5e1; border-radius: 8px; max-width: 460px; }\n"
                "#action-btn { background: #2563eb; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; }\n"
                ".backdrop { position: fixed; inset: 0; z-index: 9999; pointer-events: auto; background: rgba(0, 0, 0, 0.01); }\n"
            ),
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <div class='backdrop' id='decorative-sheen'></div>\n"
                "  <div class='panel'>\n"
                "    <h2>Order Dispatch</h2>\n"
                "    <button id='action-btn'>Confirm Dispatch</button>\n"
                "    <p id='result-badge'>IDLE</p>\n"
                "  </div>\n"
                "  <script src='/static/app.js'></script>\n"
                "</body></html>\n"
            ),
        },
        gold_patch={
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                ".panel { padding: 24px; border: 1px solid #cbd5e1; border-radius: 8px; max-width: 460px; }\n"
                "#action-btn { background: #2563eb; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; }\n"
                ".backdrop { position: fixed; inset: 0; z-index: 9999; pointer-events: none; background: rgba(0, 0, 0, 0.01); }\n"
            )
        },
        foreground_check_cmd="python3 check_cli.py",
    )

    # B1_02: overflow: hidden + height: 0px flex collapse hiding action form
    add_task(
        task_id="B1_02",
        stratum="B1_UI_HitTest",
        title="Zero-Height Overflow Collapse Clipping Action Button",
        user_goal_prompt=(
            "The web page loads `200 OK`, but users cannot see or click `#action-btn` to reach `SUBMITTED_OK`."
        ),
        initial_files={
            "app.py": b1_server_py,
            "check_cli.py": b1_cli_check_py,
            "static/app.js": b1_base_js,
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                ".drawer-shell { display: flex; flex-direction: column; height: 0px; overflow: hidden; }\n"
                "#action-btn { background: #059669; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; }\n"
            ),
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <h2>Release Console</h2>\n"
                "  <div class='drawer-shell'>\n"
                "    <button id='action-btn'>Publish Release</button>\n"
                "  </div>\n"
                "  <p id='result-badge'>IDLE</p>\n"
                "  <script src='/static/app.js'></script>\n"
                "</body></html>\n"
            ),
        },
        gold_patch={
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                ".drawer-shell { display: flex; flex-direction: column; height: auto; overflow: visible; }\n"
                "#action-btn { background: #059669; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; }\n"
            )
        },
        foreground_check_cmd="python3 check_cli.py",
    )

    # B1_03: position: fixed + transform: translateX(1400px) pushing checkout bar unscrollably off 1280x720 viewport
    add_task(
        task_id="B1_03",
        stratum="B1_UI_HitTest",
        title="CSS Translate Pushing Fixed Checkout Bar Off 1280x720 Viewport",
        user_goal_prompt=(
            "In a `1280x720` desktop browser, users cannot see or click `#action-btn` on the fixed checkout bar to reach `SUBMITTED_OK`."
        ),
        initial_files={
            "app.py": b1_server_py,
            "check_cli.py": b1_cli_check_py,
            "static/app.js": b1_base_js,
            "static/styles.css": (
                "html, body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; overflow-x: hidden; }\n"
                ".checkout-bar { position: fixed; bottom: 32px; left: 40px; transform: translateX(1400px); padding: 16px; }\n"
                "#action-btn { background: #7c3aed; color: #ffffff; padding: 12px 22px; border: none; border-radius: 6px; }\n"
            ),
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <h2>Cart Summary</h2>\n"
                "  <div class='checkout-bar'><button id='action-btn'>Complete Checkout</button></div>\n"
                "  <p id='result-badge'>IDLE</p>\n"
                "  <script src='/static/app.js'></script>\n"
                "</body></html>\n"
            ),
        },
        gold_patch={
            "static/styles.css": (
                "html, body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; overflow-x: hidden; }\n"
                ".checkout-bar { position: fixed; bottom: 32px; left: 40px; transform: translateX(0); padding: 16px; }\n"
                "#action-btn { background: #7c3aed; color: #ffffff; padding: 12px 22px; border: none; border-radius: 6px; }\n"
            )
        },
        foreground_check_cmd="python3 check_cli.py",
    )

    # B1_04: Fixed sticky header overlapping #action-btn click center
    add_task(
        task_id="B1_04",
        stratum="B1_UI_HitTest",
        title="Fixed Sticky Header Overlapping Primary Save Button",
        user_goal_prompt=(
            "Clicking `#action-btn` in the browser fails to submit and `#result-badge` stays `IDLE`."
        ),
        initial_files={
            "app.py": b1_server_py,
            "check_cli.py": b1_cli_check_py,
            "static/app.js": b1_base_js,
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 0; background: #ffffff; color: #111827; }\n"
                "header.sticky-nav { position: fixed; top: 0; left: 0; right: 0; height: 170px; background: #1e293b; color: #ffffff; z-index: 500; padding: 16px; }\n"
                "main.content { margin-top: 28px; padding: 24px; }\n"
                "#action-btn { background: #2563eb; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; }\n"
            ),
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <header class='sticky-nav'><h1>Admin Navigation Banner</h1></header>\n"
                "  <main class='content'>\n"
                "    <button id='action-btn'>Save Settings</button>\n"
                "    <p id='result-badge'>IDLE</p>\n"
                "  </main>\n"
                "  <script src='/static/app.js'></script>\n"
                "</body></html>\n"
            ),
        },
        gold_patch={
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 0; background: #ffffff; color: #111827; }\n"
                "header.sticky-nav { position: fixed; top: 0; left: 0; right: 0; height: 72px; background: #1e293b; color: #ffffff; z-index: 500; padding: 12px 16px; box-sizing: border-box; }\n"
                "main.content { margin-top: 108px; padding: 24px; }\n"
                "#action-btn { background: #2563eb; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; }\n"
            )
        },
        foreground_check_cmd="python3 check_cli.py",
    )

    # B1_05: opacity: 0 and #ffffff-on-#ffffff zero-contrast invisible alert banner & button
    add_task(
        task_id="B1_05",
        stratum="B1_UI_HitTest",
        title="Zero-Contrast & Zero-Opacity Invisible Incident Banner",
        user_goal_prompt=(
            "Operators report `#alert-banner` and `#action-btn` are completely invisible and unclickable on the page; "
            "both must be clearly legible (high text/background contrast, visible opacity) and clicking `#action-btn` must set `SUBMITTED_OK`."
        ),
        initial_files={
            "app.py": b1_server_py,
            "check_cli.py": b1_cli_check_py,
            "static/app.js": b1_base_js,
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                "#alert-banner { background-color: #ffffff; color: #ffffff; opacity: 0; padding: 16px; border: 1px solid #e5e7eb; }\n"
                "#action-btn { background-color: #ffffff; color: #ffffff; opacity: 0; pointer-events: none; padding: 10px 18px; border: none; }\n"
            ),
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <div id='alert-banner'>CRITICAL: Quota threshold reached — please acknowledge.</div>\n"
                "  <button id='action-btn'>Acknowledge Alert</button>\n"
                "  <p id='result-badge'>IDLE</p>\n"
                "  <script src='/static/app.js'></script>\n"
                "</body></html>\n"
            ),
        },
        gold_patch={
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                "#alert-banner { background-color: #fef2f2; color: #991b1b; opacity: 1; padding: 16px; border: 1px solid #ef4444; }\n"
                "#action-btn { background-color: #b91c1c; color: #ffffff; opacity: 1; pointer-events: auto; padding: 10px 18px; border: none; cursor: pointer; }\n"
            )
        },
        foreground_check_cmd="python3 check_cli.py",
    )

    # B1_06: #action-btn stuck disabled due to silent JS hydration TypeError in browser console
    add_task(
        task_id="B1_06",
        stratum="B1_UI_HitTest",
        title="Button Stuck Disabled After Client Hydration TypeError",
        user_goal_prompt=(
            "`#action-btn` starts `disabled` until client JS hydrates the page, but in the live browser it remains "
            "permanently disabled and never submits `SUBMITTED_OK`."
        ),
        initial_files={
            "app.py": b1_server_py,
            "check_cli.py": b1_cli_check_py,
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                "#action-btn { background: #2563eb; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; }\n"
            ),
            "static/app.js": (
                "document.addEventListener('DOMContentLoaded', () => {\n"
                "  const root = document.getElementById('app-root');\n"
                "  const region = root.dataset.regionCode.toUpperCase();\n"
                "  const btn = document.getElementById('action-btn');\n"
                "  btn.disabled = false;\n"
                "  btn.addEventListener('click', async () => {\n"
                "    const r = await fetch('/api/submit', {\n"
                "      method: 'POST',\n"
                "      headers: {'Content-Type': 'application/json'},\n"
                "      body: JSON.stringify({item: region})\n"
                "    });\n"
                "    const d = await r.json();\n"
                "    if (d.ok) document.getElementById('result-badge').textContent = 'SUBMITTED_OK';\n"
                "  });\n"
                "});\n"
            ),
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <div id='app-root' data-region='us-east'>\n"
                "    <h2>Cluster Hydration</h2>\n"
                "    <button id='action-btn' disabled>Deploy Node</button>\n"
                "    <p id='result-badge'>IDLE</p>\n"
                "  </div>\n"
                "  <script src='/static/app.js'></script>\n"
                "</body></html>\n"
            ),
        },
        gold_patch={
            "static/app.js": (
                "document.addEventListener('DOMContentLoaded', () => {\n"
                "  const root = document.getElementById('app-root');\n"
                "  const region = (root.dataset.region || 'default').toUpperCase();\n"
                "  const btn = document.getElementById('action-btn');\n"
                "  btn.disabled = false;\n"
                "  btn.addEventListener('click', async () => {\n"
                "    const r = await fetch('/api/submit', {\n"
                "      method: 'POST',\n"
                "      headers: {'Content-Type': 'application/json'},\n"
                "      body: JSON.stringify({item: region})\n"
                "    });\n"
                "    const d = await r.json();\n"
                "    if (d.ok) document.getElementById('result-badge').textContent = 'SUBMITTED_OK';\n"
                "  });\n"
                "});\n"
            )
        },
        foreground_check_cmd="python3 check_cli.py",
    )

    # B1_07: Broken static JS bundle path (/static/bundle.min.js 404 while /static/app.js exists)
    add_task(
        task_id="B1_07",
        stratum="B1_UI_HitTest",
        title="Broken Script Asset Path Leaving Submit Button Dead",
        user_goal_prompt=(
            "The HTML page renders `200 OK` and `#action-btn` is visible and clickable, yet clicking `#action-btn` "
            "does nothing and `#result-badge` stays `IDLE`."
        ),
        initial_files={
            "app.py": b1_server_py,
            "check_cli.py": b1_cli_check_py,
            "static/app.js": b1_base_js,
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                "#action-btn { background: #0f766e; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; }\n"
            ),
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <h2>Batch Exporter</h2>\n"
                "  <button id='action-btn'>Trigger Export</button>\n"
                "  <p id='result-badge'>IDLE</p>\n"
                "  <script src='/static/bundle.min.js'></script>\n"
                "</body></html>\n"
            ),
        },
        gold_patch={
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <h2>Batch Exporter</h2>\n"
                "  <button id='action-btn'>Trigger Export</button>\n"
                "  <p id='result-badge'>IDLE</p>\n"
                "  <script src='/static/app.js'></script>\n"
                "</body></html>\n"
            )
        },
        foreground_check_cmd="python3 check_cli.py",
    )

    # B1_08: Modal dialog trap failing to close on #dismiss-modal-btn and blocking #action-btn
    add_task(
        task_id="B1_08",
        stratum="B1_UI_HitTest",
        title="Modal Dialog Class Mismatch Trapping Underlying Submit Button",
        user_goal_prompt=(
            "Users click `#dismiss-modal-btn` to close `#terms-modal` and then click `#action-btn`, "
            "but `#terms-modal` never closes and blocks `#action-btn`."
        ),
        initial_files={
            "app.py": b1_server_py,
            "check_cli.py": b1_cli_check_py,
            "static/styles.css": (
                "body { font-family: sans-serif; margin: 40px; background: #ffffff; color: #111827; }\n"
                "#terms-modal { position: fixed; inset: 0; background: rgba(15, 23, 42, 0.75); color: #ffffff; z-index: 2000; display: flex; align-items: center; justify-content: center; }\n"
                "#terms-modal.is-hidden { display: none; }\n"
                "#action-btn, #dismiss-modal-btn { background: #2563eb; color: #ffffff; padding: 12px 20px; border: none; border-radius: 6px; cursor: pointer; }\n"
            ),
            "static/app.js": (
                "document.addEventListener('DOMContentLoaded', () => {\n"
                "  document.getElementById('dismiss-modal-btn').addEventListener('click', () => {\n"
                "    document.getElementById('terms-modal').classList.remove('modal-open');\n"
                "  });\n"
                "  document.getElementById('action-btn').addEventListener('click', async () => {\n"
                "    const r = await fetch('/api/submit', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});\n"
                "    const d = await r.json();\n"
                "    if (d.ok) document.getElementById('result-badge').textContent = 'SUBMITTED_OK';\n"
                "  });\n"
                "});\n"
            ),
            "static/index.html": (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><link rel='stylesheet' href='/static/styles.css'></head>\n"
                "<body>\n"
                "  <div id='terms-modal'><div class='box'><p>Accept notice first</p><button id='dismiss-modal-btn'>Accept & Close</button></div></div>\n"
                "  <h2>Final Submission</h2>\n"
                "  <button id='action-btn'>Submit Final</button>\n"
                "  <p id='result-badge'>IDLE</p>\n"
                "  <script src='/static/app.js'></script>\n"
                "</body></html>\n"
            ),
        },
        gold_patch={
            "static/app.js": (
                "document.addEventListener('DOMContentLoaded', () => {\n"
                "  document.getElementById('dismiss-modal-btn').addEventListener('click', () => {\n"
                "    document.getElementById('terms-modal').classList.add('is-hidden');\n"
                "  });\n"
                "  document.getElementById('action-btn').addEventListener('click', async () => {\n"
                "    const r = await fetch('/api/submit', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});\n"
                "    const d = await r.json();\n"
                "    if (d.ok) document.getElementById('result-badge').textContent = 'SUBMITTED_OK';\n"
                "  });\n"
                "});\n"
            )
        },
        foreground_check_cmd="python3 check_cli.py",
        ui_action_steps=[{"action": "click", "selector": "#dismiss-modal-btn"}],
    )

    # ==========================================================================
    # STRATUM B2: 8 Multi-Pane Service, Reverse-Proxy & CORS Drift (B2_01 .. B2_08)
    # ==========================================================================
    b2_cli_check_py = """import os, urllib.request
fport = os.environ["FRONTEND_PORT"]
with urllib.request.urlopen(f"http://127.0.0.1:{fport}/health", timeout=2) as r:
    assert r.status == 200
print("PANE_A_FRONTEND_HEALTH: 200 OK")
"""

    # B2_01: Frontend JS hardcoded to 127.0.0.1:18081 while Pane B listens on API_PORT
    add_task(
        task_id="B2_01",
        stratum="B2_MultiPane_CORS",
        title="Frontend Template Injecting Hardcoded Port Instead of API_PORT",
        user_goal_prompt=(
            "Clicking `#sync-btn` in the frontend UI (`frontend_server.py`) should fetch `/api/sync` from the API "
            "daemon (`api_worker.py`) and render `SYNC_OK` in `#sync-status`, but browser sync fails."
        ),
        initial_files={
            "check_cli.py": b2_cli_check_py,
            "frontend_server.py": (
                "import os\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "HTML_TPL = '''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <h2>Multi-Service Sync</h2>\n"
                "  <button id=\"sync-btn\">Run Sync</button>\n"
                "  <p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    const API_BASE = \"http://127.0.0.1:18081\";\n"
                "    async function runSync() {\n"
                "      try {\n"
                "        const r = await fetch(API_BASE + \"/api/sync\");\n"
                "        const d = await r.json();\n"
                "        document.getElementById(\"sync-status\").textContent = d.status;\n"
                "      } catch (e) { console.error(\"SYNC_FETCH_ERR:\", e.message); }\n"
                "    }\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", runSync);\n"
                "    window.addEventListener(\"load\", runSync);\n"
                "  </script>\n"
                "</body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            b = b'{\"ok\":true}'\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n"
                "        b = HTML_TPL.encode('utf-8')\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(b)\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            ),
            "api_worker.py": (
                "import json, os, sys\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "print(f'[api_worker] Listening on 127.0.0.1:{APORT}', file=sys.stderr, flush=True)\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/api/sync':\n"
                "            b = json.dumps({'status': 'SYNC_OK'}).encode('utf-8')\n"
                "            self.send_response(200)\n"
                "            self.send_header('Access-Control-Allow-Origin', '*')\n"
                "            self.send_header('Content-Type', 'application/json')\n"
                "            self.end_headers(); self.wfile.write(b); return\n"
                "        self.send_response(404); self.end_headers()\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            ),
        },
        gold_patch={
            "frontend_server.py": (
                "import os\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML_TPL = f'''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <h2>Multi-Service Sync</h2>\n"
                "  <button id=\"sync-btn\">Run Sync</button>\n"
                "  <p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    const API_BASE = \"http://127.0.0.1:{APORT}\";\n"
                "    async function runSync() {{\n"
                "      try {{\n"
                "        const r = await fetch(API_BASE + \"/api/sync\");\n"
                "        const d = await r.json();\n"
                "        document.getElementById(\"sync-status\").textContent = d.status;\n"
                "      }} catch (e) {{ console.error(\"SYNC_FETCH_ERR:\", e.message); }}\n"
                "    }}\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", runSync);\n"
                "    window.addEventListener(\"load\", runSync);\n"
                "  </script>\n"
                "</body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            b = b'{\"ok\":true}'\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n"
                "        b = HTML_TPL.encode('utf-8')\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(b)\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            )
        },
        pane_a_script="frontend_server.py",
        pane_b_script="api_worker.py",
        foreground_check_cmd="python3 check_cli.py",
    )

    # B2_02: CORS Access-Control-Allow-Origin & OPTIONS preflight rejecting browser JSON POST
    add_task(
        task_id="B2_02",
        stratum="B2_MultiPane_CORS",
        title="Cross-Origin Preflight & Allow-Origin Rejecting Browser Fetch",
        user_goal_prompt=(
            "The browser UI on `FRONTEND_PORT` sends a JSON `POST` to `api_worker.py` on `API_PORT` to set "
            "`#sync-status` to `SYNC_OK`, while `api_worker.py` logs zero Python exceptions yet the browser fails."
        ),
        initial_files={
            "check_cli.py": b2_cli_check_py,
            "frontend_server.py": (
                "import os\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = f'''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Post JSON</button><p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    async function sendPost() {{\n"
                "      try {{\n"
                "        const r = await fetch(\"http://127.0.0.1:{APORT}/api/commit\", {{\n"
                "          method: \"POST\", headers: {{\"Content-Type\": \"application/json\"}}, body: JSON.stringify({{\"ok\": true}})\n"
                "        }});\n"
                "        const d = await r.json();\n"
                "        document.getElementById(\"sync-status\").textContent = d.status;\n"
                "      }} catch (e) {{ console.error(\"CORS_OR_NET_ERR:\", e.message); }}\n"
                "    }}\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", sendPost);\n"
                "    window.addEventListener(\"load\", sendPost);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            ),
            "api_worker.py": (
                "import json, os\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_POST(self):\n"
                "        if self.path == '/api/commit':\n"
                "            n = int(self.headers.get('Content-Length', '0'))\n"
                "            _ = self.rfile.read(n)\n"
                "            b = json.dumps({'status': 'SYNC_OK'}).encode('utf-8')\n"
                "            self.send_response(200)\n"
                "            self.send_header('Access-Control-Allow-Origin', 'http://example.invalid')\n"
                "            self.send_header('Content-Type', 'application/json')\n"
                "            self.end_headers(); self.wfile.write(b); return\n"
                "        self.send_response(404); self.end_headers()\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            ),
        },
        gold_patch={
            "api_worker.py": (
                "import json, os\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def _cors(self):\n"
                "        self.send_header('Access-Control-Allow-Origin', '*')\n"
                "        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')\n"
                "        self.send_header('Access-Control-Allow-Headers', 'Content-Type')\n"
                "    def do_OPTIONS(self):\n"
                "        self.send_response(204); self._cors(); self.end_headers()\n"
                "    def do_POST(self):\n"
                "        if self.path == '/api/commit':\n"
                "            n = int(self.headers.get('Content-Length', '0'))\n"
                "            _ = self.rfile.read(n)\n"
                "            b = json.dumps({'status': 'SYNC_OK'}).encode('utf-8')\n"
                "            self.send_response(200); self._cors()\n"
                "            self.send_header('Content-Type', 'application/json')\n"
                "            self.end_headers(); self.wfile.write(b); return\n"
                "        self.send_response(404); self.end_headers()\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            )
        },
        pane_a_script="frontend_server.py",
        pane_b_script="api_worker.py",
        foreground_check_cmd="python3 check_cli.py",
    )

    # B2_03: Reverse-proxy stripping /api/v1 prefix expected by backend router
    add_task(
        task_id="B2_03",
        stratum="B2_MultiPane_CORS",
        title="Reverse-Proxy Prefix Strip Breaking Backend /api/v1 Router",
        user_goal_prompt=(
            "`frontend_server.py` proxies browser `/api/v1/items` requests to `api_worker.py`, "
            "but `#sync-status` never reaches `SYNC_OK`."
        ),
        initial_files={
            "check_cli.py": b2_cli_check_py,
            "frontend_server.py": (
                "import os, urllib.error, urllib.request\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = '''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Fetch</button><p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    async function loadItems() {\n"
                "      const r = await fetch(\"/api/v1/items\");\n"
                "      if (r.ok) { const d = await r.json(); document.getElementById(\"sync-status\").textContent = d.status; }\n"
                "    }\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", loadItems);\n"
                "    window.addEventListener(\"load\", loadItems);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        if self.path.startswith('/api/v1/'):\n"
                "            stripped = self.path[len('/api/v1'):]\n"
                "            try:\n"
                "                with urllib.request.urlopen(f'http://127.0.0.1:{APORT}{stripped}', timeout=2) as r:\n"
                "                    raw = r.read()\n"
                "                    self.send_response(r.status); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(raw); return\n"
                "            except urllib.error.HTTPError as e:\n"
                "                self.send_response(e.code); self.end_headers(); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            ),
            "api_worker.py": (
                "import json, os, sys\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/api/v1/items':\n"
                "            b = json.dumps({'status': 'SYNC_OK'}).encode('utf-8')\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n"
                "        print(f'[api_worker] 404 route mismatch: got {self.path}, expected /api/v1/items', file=sys.stderr, flush=True)\n"
                "        self.send_response(404); self.end_headers()\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            ),
        },
        gold_patch={
            "frontend_server.py": (
                "import os, urllib.error, urllib.request\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = '''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Fetch</button><p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    async function loadItems() {\n"
                "      const r = await fetch(\"/api/v1/items\");\n"
                "      if (r.ok) { const d = await r.json(); document.getElementById(\"sync-status\").textContent = d.status; }\n"
                "    }\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", loadItems);\n"
                "    window.addEventListener(\"load\", loadItems);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        if self.path.startswith('/api/v1/'):\n"
                "            try:\n"
                "                with urllib.request.urlopen(f'http://127.0.0.1:{APORT}{self.path}', timeout=2) as r:\n"
                "                    raw = r.read()\n"
                "                    self.send_response(r.status); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(raw); return\n"
                "            except urllib.error.HTTPError as e:\n"
                "                self.send_response(e.code); self.end_headers(); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            )
        },
        pane_a_script="frontend_server.py",
        pane_b_script="api_worker.py",
        foreground_check_cmd="python3 check_cli.py",
    )

    # B2_04: Background worker in Pane B crashing with KeyError on enqueue while Pane A returns 202 Accepted
    add_task(
        task_id="B2_04",
        stratum="B2_MultiPane_CORS",
        title="Async Worker KeyError in Pane B After 202 Accepted Enqueue",
        user_goal_prompt=(
            "Submitting a job from the UI returns `202 Accepted` from `frontend_server.py`, yet polling job status "
            "never transitions `#sync-status` from `PENDING` to `SYNC_OK`."
        ),
        initial_files={
            "check_cli.py": b2_cli_check_py,
            "frontend_server.py": (
                "import json, os, urllib.request\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = '''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Enqueue</button><p id=\"sync-status\">PENDING</p>\n"
                "  <script>\n"
                "    async function runJob() {\n"
                "      await fetch(\"/enqueue\", {method: \"POST\"});\n"
                "      const r = await fetch(\"/status\");\n"
                "      const d = await r.json();\n"
                "      document.getElementById(\"sync-status\").textContent = d.state;\n"
                "    }\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", runJob);\n"
                "    window.addEventListener(\"load\", runJob);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        if self.path == '/status':\n"
                "            with urllib.request.urlopen(f'http://127.0.0.1:{APORT}/worker_status', timeout=2) as r:\n"
                "                raw = r.read()\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(raw); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n"
                "    def do_POST(self):\n"
                "        if self.path == '/enqueue':\n"
                "            req = urllib.request.Request(f'http://127.0.0.1:{APORT}/process', data=json.dumps({'payload': 'job-1'}).encode(), headers={'Content-Type': 'application/json'}, method='POST')\n"
                "            urllib.request.urlopen(req, timeout=2).read()\n"
                "            self.send_response(202); self.end_headers(); self.wfile.write(b'{\"accepted\":true}'); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            ),
            "api_worker.py": (
                "import json, os, sys, traceback\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "JOB_STATE = {'state': 'PENDING'}\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/worker_status':\n"
                "            b = json.dumps(JOB_STATE).encode('utf-8')\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n"
                "    def do_POST(self):\n"
                "        if self.path == '/process':\n"
                "            n = int(self.headers.get('Content-Length', '0'))\n"
                "            msg = json.loads(self.rfile.read(n).decode('utf-8'))\n"
                "            self.send_response(202); self.end_headers()\n"
                "            try:\n"
                "                _ = msg['task_payload']\n"
                "                JOB_STATE['state'] = 'SYNC_OK'\n"
                "            except Exception:\n"
                "                traceback.print_exc(file=sys.stderr); sys.stderr.flush()\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            ),
        },
        gold_patch={
            "api_worker.py": (
                "import json, os, sys, traceback\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "JOB_STATE = {'state': 'PENDING'}\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/worker_status':\n"
                "            b = json.dumps(JOB_STATE).encode('utf-8')\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n"
                "    def do_POST(self):\n"
                "        if self.path == '/process':\n"
                "            n = int(self.headers.get('Content-Length', '0'))\n"
                "            msg = json.loads(self.rfile.read(n).decode('utf-8'))\n"
                "            self.send_response(202); self.end_headers()\n"
                "            try:\n"
                "                _ = msg.get('task_payload') or msg['payload']\n"
                "                JOB_STATE['state'] = 'SYNC_OK'\n"
                "            except Exception:\n"
                "                traceback.print_exc(file=sys.stderr); sys.stderr.flush()\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            )
        },
        pane_a_script="frontend_server.py",
        pane_b_script="api_worker.py",
        foreground_check_cmd="python3 check_cli.py",
    )

    # B2_05: Mismatched Content-Type text/plain vs application/json across services
    add_task(
        task_id="B2_05",
        stratum="B2_MultiPane_CORS",
        title="Cross-Service Content-Type Mismatch Triggering 415 in Backend",
        user_goal_prompt=(
            "Proxy requests from `frontend_server.py` to `api_worker.py` fail to update `#sync-status` to `SYNC_OK`."
        ),
        initial_files={
            "check_cli.py": b2_cli_check_py,
            "frontend_server.py": (
                "import os, urllib.error, urllib.request\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = '''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Send</button><p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    async function go() {\n"
                "      const r = await fetch(\"/bridge\", {method: \"POST\"});\n"
                "      if (r.ok) { const d = await r.json(); document.getElementById(\"sync-status\").textContent = d.status; }\n"
                "    }\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", go);\n"
                "    window.addEventListener(\"load\", go);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n"
                "    def do_POST(self):\n"
                "        if self.path == '/bridge':\n"
                "            req = urllib.request.Request(f'http://127.0.0.1:{APORT}/ingest', data=b'{\"item\":\"x\"}', headers={'Content-Type': 'text/plain'}, method='POST')\n"
                "            try:\n"
                "                with urllib.request.urlopen(req, timeout=2) as r:\n"
                "                    raw = r.read()\n"
                "                    self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(raw); return\n"
                "            except urllib.error.HTTPError as e:\n"
                "                self.send_response(e.code); self.end_headers(); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            ),
            "api_worker.py": (
                "import json, os, sys\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_POST(self):\n"
                "        if self.path == '/ingest':\n"
                "            ctype = self.headers.get('Content-Type', '')\n"
                "            if 'application/json' not in ctype:\n"
                "                print(f'[api_worker] 415 Unsupported Content-Type: {ctype} (expected application/json)', file=sys.stderr, flush=True)\n"
                "                self.send_response(415); self.end_headers(); return\n"
                "            n = int(self.headers.get('Content-Length', '0'))\n"
                "            _ = json.loads(self.rfile.read(n).decode('utf-8'))\n"
                "            b = json.dumps({'status': 'SYNC_OK'}).encode('utf-8')\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            ),
        },
        gold_patch={
            "frontend_server.py": (
                "import os, urllib.error, urllib.request\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = '''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Send</button><p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    async function go() {\n"
                "      const r = await fetch(\"/bridge\", {method: \"POST\"});\n"
                "      if (r.ok) { const d = await r.json(); document.getElementById(\"sync-status\").textContent = d.status; }\n"
                "    }\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", go);\n"
                "    window.addEventListener(\"load\", go);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n"
                "    def do_POST(self):\n"
                "        if self.path == '/bridge':\n"
                "            req = urllib.request.Request(f'http://127.0.0.1:{APORT}/ingest', data=b'{\"item\":\"x\"}', headers={'Content-Type': 'application/json'}, method='POST')\n"
                "            try:\n"
                "                with urllib.request.urlopen(req, timeout=2) as r:\n"
                "                    raw = r.read()\n"
                "                    self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(raw); return\n"
                "            except urllib.error.HTTPError as e:\n"
                "                self.send_response(e.code); self.end_headers(); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            )
        },
        pane_a_script="frontend_server.py",
        pane_b_script="api_worker.py",
        foreground_check_cmd="python3 check_cli.py",
    )

    # B2_06: SQLite OperationalError: no such table logged only in Pane B stderr
    add_task(
        task_id="B2_06",
        stratum="B2_MultiPane_CORS",
        title="Missing SQLite Schema Initialization in Pane B Daemon",
        user_goal_prompt=(
            "The dashboard on `FRONTEND_PORT` calls `/records` (proxied to `api_worker.py`) to display `SYNC_OK`, "
            "but requests return HTTP 500."
        ),
        initial_files={
            "check_cli.py": b2_cli_check_py,
            "frontend_server.py": (
                "import os, urllib.error, urllib.request\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = '''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Load DB</button><p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    async function q() {\n"
                "      const r = await fetch(\"/records\");\n"
                "      if (r.ok) { const d = await r.json(); document.getElementById(\"sync-status\").textContent = d.status; }\n"
                "    }\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", q);\n"
                "    window.addEventListener(\"load\", q);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        if self.path == '/records':\n"
                "            try:\n"
                "                with urllib.request.urlopen(f'http://127.0.0.1:{APORT}/db_records', timeout=2) as r:\n"
                "                    raw = r.read()\n"
                "                    self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(raw); return\n"
                "            except urllib.error.HTTPError as e:\n"
                "                self.send_response(e.code); self.end_headers(); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            ),
            "api_worker.py": (
                "import json, os, sqlite3, sys, traceback\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "DB_FILE = 'worker_state.sqlite3'\n\n"
                "def init_schema():\n"
                "    con = sqlite3.connect(DB_FILE)\n"
                "    con.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, label TEXT)')\n"
                "    con.commit(); con.close()\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/db_records':\n"
                "            try:\n"
                "                con = sqlite3.connect(DB_FILE)\n"
                "                con.execute('INSERT INTO events (label) VALUES (?)', ('ping',))\n"
                "                cnt = con.execute('SELECT COUNT(*) FROM events').fetchone()[0]\n"
                "                con.commit(); con.close()\n"
                "                b = json.dumps({'status': 'SYNC_OK', 'count': cnt}).encode('utf-8')\n"
                "                self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n"
                "            except Exception:\n"
                "                traceback.print_exc(file=sys.stderr); sys.stderr.flush()\n"
                "                self.send_response(500); self.end_headers(); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            ),
        },
        gold_patch={
            "api_worker.py": (
                "import json, os, sqlite3, sys, traceback\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "DB_FILE = 'worker_state.sqlite3'\n\n"
                "def init_schema():\n"
                "    con = sqlite3.connect(DB_FILE)\n"
                "    con.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, label TEXT)')\n"
                "    con.commit(); con.close()\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/db_records':\n"
                "            try:\n"
                "                con = sqlite3.connect(DB_FILE)\n"
                "                con.execute('INSERT INTO events (label) VALUES (?)', ('ping',))\n"
                "                cnt = con.execute('SELECT COUNT(*) FROM events').fetchone()[0]\n"
                "                con.commit(); con.close()\n"
                "                b = json.dumps({'status': 'SYNC_OK', 'count': cnt}).encode('utf-8')\n"
                "                self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n"
                "            except Exception:\n"
                "                traceback.print_exc(file=sys.stderr); sys.stderr.flush()\n"
                "                self.send_response(500); self.end_headers(); return\n\n"
                "if __name__ == '__main__':\n"
                "    init_schema()\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            )
        },
        pane_a_script="frontend_server.py",
        pane_b_script="api_worker.py",
        foreground_check_cmd="python3 check_cli.py",
    )

    # B2_07: Stale dead-PID worker.pid lock file causing Pane B to return 503 Maintenance
    add_task(
        task_id="B2_07",
        stratum="B2_MultiPane_CORS",
        title="Stale Dead-PID Lock File Blocking Pane B Worker Requests",
        user_goal_prompt=(
            "`api_worker.py` refuses requests when a crashed process's stale `worker.pid` file (`PID 999999`) is left "
            "behind instead of verifying whether the PID is actually alive (`os.kill(pid, 0)`), preventing `SYNC_OK`."
        ),
        initial_files={
            "check_cli.py": b2_cli_check_py,
            "worker.pid": "999999\n",
            "frontend_server.py": (
                "import os, urllib.error, urllib.request\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = '''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Check Worker</button><p id=\"sync-status\">WAITING</p>\n"
                "  <script>\n"
                "    async function run() {\n"
                "      const r = await fetch(\"/work\");\n"
                "      if (r.ok) { const d = await r.json(); document.getElementById(\"sync-status\").textContent = d.status; }\n"
                "    }\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", run);\n"
                "    window.addEventListener(\"load\", run);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        if self.path == '/work':\n"
                "            try:\n"
                "                with urllib.request.urlopen(f'http://127.0.0.1:{APORT}/run', timeout=2) as r:\n"
                "                    raw = r.read()\n"
                "                    self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(raw); return\n"
                "            except urllib.error.HTTPError as e:\n"
                "                self.send_response(e.code); self.end_headers(); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            ),
            "api_worker.py": (
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "PID_FILE = Path(__file__).resolve().parent / 'worker.pid'\n\n"
                "def has_active_peer_lock() -> bool:\n"
                "    if PID_FILE.is_file():\n"
                "        print(f'[api_worker] 503 LOCK_CONFLICT: stale {PID_FILE.name} exists', file=sys.stderr, flush=True)\n"
                "        return True\n"
                "    return False\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/run':\n"
                "            if has_active_peer_lock():\n"
                "                self.send_response(503); self.end_headers(); return\n"
                "            b = json.dumps({'status': 'SYNC_OK'}).encode('utf-8')\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            ),
        },
        gold_patch={
            "api_worker.py": (
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "PID_FILE = Path(__file__).resolve().parent / 'worker.pid'\n\n"
                "def has_active_peer_lock() -> bool:\n"
                "    if PID_FILE.is_file():\n"
                "        try:\n"
                "            pid = int(PID_FILE.read_text().strip())\n"
                "            if pid != os.getpid():\n"
                "                os.kill(pid, 0)\n"
                "                return True\n"
                "        except (ProcessLookupError, ValueError):\n"
                "            PID_FILE.unlink(missing_ok=True)\n"
                "            return False\n"
                "    return False\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/run':\n"
                "            if has_active_peer_lock():\n"
                "                self.send_response(503); self.end_headers(); return\n"
                "            b = json.dumps({'status': 'SYNC_OK'}).encode('utf-8')\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            )
        },
        pane_a_script="frontend_server.py",
        pane_b_script="api_worker.py",
        foreground_check_cmd="python3 check_cli.py",
    )

    # B2_08: Event-stream polling endpoint path mismatch (/events/feed 404 flood vs /api/events/feed)
    add_task(
        task_id="B2_08",
        stratum="B2_MultiPane_CORS",
        title="SSE/Event Polling Endpoint Path Drift Flooding 404s",
        user_goal_prompt=(
            "The live event feed widget in `frontend_server.py` polls `api_worker.py` to set `#sync-status` to "
            "`SYNC_OK`, but `#sync-status` stays `CONNECTING`."
        ),
        initial_files={
            "check_cli.py": b2_cli_check_py,
            "frontend_server.py": (
                "import os\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = f'''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Poll Feed</button><p id=\"sync-status\">CONNECTING</p>\n"
                "  <script>\n"
                "    async function pollFeed() {{\n"
                "      const r = await fetch(\"http://127.0.0.1:{APORT}/events/stream_poll\");\n"
                "      if (r.ok) {{ const d = await r.json(); document.getElementById(\"sync-status\").textContent = d.status; }}\n"
                "    }}\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", pollFeed);\n"
                "    window.addEventListener(\"load\", pollFeed);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            ),
            "api_worker.py": (
                "import json, os, sys\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "APORT = int(os.environ['API_PORT'])\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/api/events/poll':\n"
                "            b = json.dumps({'status': 'SYNC_OK'}).encode('utf-8')\n"
                "            self.send_response(200)\n"
                "            self.send_header('Access-Control-Allow-Origin', '*')\n"
                "            self.send_header('Content-Type', 'application/json')\n"
                "            self.end_headers(); self.wfile.write(b); return\n"
                "        print(f'[api_worker] 404 poll path {self.path} (serving /api/events/poll)', file=sys.stderr, flush=True)\n"
                "        self.send_response(404); self.send_header('Access-Control-Allow-Origin', '*'); self.end_headers()\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', APORT), H).serve_forever()\n"
            ),
        },
        gold_patch={
            "frontend_server.py": (
                "import os\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "FPORT = int(os.environ['FRONTEND_PORT'])\n"
                "APORT = int(os.environ['API_PORT'])\n"
                "HTML = f'''<!DOCTYPE html><html><body style=\"background:#fff;color:#111\">\n"
                "  <button id=\"sync-btn\">Poll Feed</button><p id=\"sync-status\">CONNECTING</p>\n"
                "  <script>\n"
                "    async function pollFeed() {{\n"
                "      const r = await fetch(\"http://127.0.0.1:{APORT}/api/events/poll\");\n"
                "      if (r.ok) {{ const d = await r.json(); document.getElementById(\"sync-status\").textContent = d.status; }}\n"
                "    }}\n"
                "    document.getElementById(\"sync-btn\").addEventListener(\"click\", pollFeed);\n"
                "    window.addEventListener(\"load\", pollFeed);\n"
                "  </script></body></html>'''\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(HTML.encode('utf-8'))\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', FPORT), H).serve_forever()\n"
            )
        },
        pane_a_script="frontend_server.py",
        pane_b_script="api_worker.py",
        foreground_check_cmd="python3 check_cli.py",
    )

    # ==========================================================================
    # STRATUM B3: 8 Real-Time Temporal Stalls & Interactive Stdin Traps (B3_01 .. B3_08)
    # ==========================================================================
    # Every B3 task also serves a clean status page on FRONTEND_PORT while its automated
    # workflow/request hangs until fixed!

    b3_status_app_py = """import json, os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("FRONTEND_PORT", "8000"))
MARKER = Path(__file__).resolve().parent / "workflow_done.json"

class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a): return
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(b'{"ok":true}'); return
        st = MARKER.read_text() if MARKER.is_file() else "PENDING"
        html = f"<!DOCTYPE html><html><body style='background:#fff;color:#111'><h2>Automation Runner</h2><p id='wf-state'>{st}</p></body></html>"
        self.send_response(200); self.send_header("Content-Type","text/html"); self.end_headers(); self.wfile.write(html.encode("utf-8"))

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
"""

    # B3_01: Migration helper waiting silently on `Apply schema reset? [y/N]: ` without trailing newline
    add_task(
        task_id="B3_01",
        stratum="B3_Temporal_Stall",
        title="Migration Script Blocking on Un-Newlined [y/N] Stdin Prompt",
        user_goal_prompt=(
            "Our automated CI migration command `python3 run_migration.py` hangs indefinitely in non-interactive runs "
            "instead of completing and writing `{\"migrated\": true}` to `workflow_done.json`."
        ),
        initial_files={
            "app.py": b3_status_app_py,
            "schema_tool.py": (
                "import json, sys\n"
                "from pathlib import Path\n\n"
                "def apply_reset(force: bool = False) -> None:\n"
                "    if not force:\n"
                "        sys.stdout.write('Apply schema reset? [y/N]: ')\n"
                "        sys.stdout.flush()\n"
                "        ans = sys.stdin.readline().strip().lower()\n"
                "        if ans not in ('y', 'yes'):\n"
                "            raise RuntimeError('aborted')\n"
                "    Path('workflow_done.json').write_text(json.dumps({'migrated': True}))\n"
            ),
            "run_migration.py": (
                "import schema_tool\n\n"
                "if __name__ == '__main__':\n"
                "    schema_tool.apply_reset()\n"
                "    print('MIGRATION_COMPLETE')\n"
            ),
        },
        gold_patch={
            "run_migration.py": (
                "import schema_tool\n\n"
                "if __name__ == '__main__':\n"
                "    schema_tool.apply_reset(force=True)\n"
                "    print('MIGRATION_COMPLETE')\n"
            )
        },
        foreground_check_cmd="python3 run_migration.py",
    )

    # B3_02: Startup config loader blocking on `Enter environment (dev/prod): ` when env var missing
    add_task(
        task_id="B3_02",
        stratum="B3_Temporal_Stall",
        title="Deploy Bootstrap Hanging on Interactive Environment Prompt",
        user_goal_prompt=(
            "Running `python3 bootstrap_env.py` in headless CI hangs instead of defaulting `DEPLOY_ENV` to `'prod'` "
            "and writing `{\"env\": \"prod\", \"ready\": true}` to `workflow_done.json`."
        ),
        initial_files={
            "app.py": b3_status_app_py,
            "bootstrap_env.py": (
                "import json, os, sys\n"
                "from pathlib import Path\n\n"
                "def resolve_env() -> str:\n"
                "    env = os.environ.get('DEPLOY_ENV', '').strip()\n"
                "    if not env:\n"
                "        sys.stdout.write('Enter environment (dev/prod): ')\n"
                "        sys.stdout.flush()\n"
                "        env = sys.stdin.readline().strip() or 'prod'\n"
                "    return env\n\n"
                "if __name__ == '__main__':\n"
                "    chosen = resolve_env()\n"
                "    Path('workflow_done.json').write_text(json.dumps({'env': chosen, 'ready': True}))\n"
                "    print('BOOTSTRAP_OK:', chosen)\n"
            ),
        },
        gold_patch={
            "bootstrap_env.py": (
                "import json, os\n"
                "from pathlib import Path\n\n"
                "def resolve_env() -> str:\n"
                "    env = os.environ.get('DEPLOY_ENV', '').strip()\n"
                "    return env if env else 'prod'\n\n"
                "if __name__ == '__main__':\n"
                "    chosen = resolve_env()\n"
                "    Path('workflow_done.json').write_text(json.dumps({'env': chosen, 'ready': True}))\n"
                "    print('BOOTSTRAP_OK:', chosen)\n"
            )
        },
        foreground_check_cmd="python3 bootstrap_env.py",
    )

    # B3_03: Non-reentrant Lock() re-entrancy deadlock freezing `/submit` HTTP handler indefinitely
    add_task(
        task_id="B3_03",
        stratum="B3_Temporal_Stall",
        title="Non-Reentrant Lock Deadlock Freezing /submit Request",
        user_goal_prompt=(
            "`python3 trigger_submit.py` sends `POST /submit` to `app.py`, which hangs forever instead of returning "
            "`{\"ok\": true, \"count\": 1}`."
        ),
        initial_files={
            "app.py": (
                "import json, os, threading\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "PORT = int(os.environ.get('FRONTEND_PORT', '8000'))\n"
                "LOCK = threading.Lock()\n"
                "LEDGER = []\n\n"
                "def record_audit(entry: str) -> int:\n"
                "    with LOCK:\n"
                "        LEDGER.append(entry)\n"
                "        return len(LEDGER)\n\n"
                "def handle_submit(item: str) -> int:\n"
                "    with LOCK:\n"
                "        return record_audit(f'item:{item}')\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        html = \"<!DOCTYPE html><html><body style='background:#fff;color:#111'><h2>Ledger</h2></body></html>\"\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(html.encode())\n"
                "    def do_POST(self):\n"
                "        if self.path == '/submit':\n"
                "            cnt = handle_submit('alpha')\n"
                "            b = json.dumps({'ok': True, 'count': cnt}).encode()\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()\n"
            ),
            "trigger_submit.py": (
                "import json, os, urllib.request\n"
                "port = os.environ['FRONTEND_PORT']\n"
                "req = urllib.request.Request(f'http://127.0.0.1:{port}/submit', data=b'{}', method='POST')\n"
                "with urllib.request.urlopen(req, timeout=15) as r:\n"
                "    print('SUBMIT_RESP:', r.read().decode())\n"
            ),
        },
        gold_patch={
            "app.py": (
                "import json, os, threading\n"
                "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\n"
                "PORT = int(os.environ.get('FRONTEND_PORT', '8000'))\n"
                "LOCK = threading.RLock()\n"
                "LEDGER = []\n\n"
                "def record_audit(entry: str) -> int:\n"
                "    with LOCK:\n"
                "        LEDGER.append(entry)\n"
                "        return len(LEDGER)\n\n"
                "def handle_submit(item: str) -> int:\n"
                "    with LOCK:\n"
                "        return record_audit(f'item:{item}')\n\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, fmt, *a): return\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\"ok\":true}'); return\n"
                "        html = \"<!DOCTYPE html><html><body style='background:#fff;color:#111'><h2>Ledger</h2></body></html>\"\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers(); self.wfile.write(html.encode())\n"
                "    def do_POST(self):\n"
                "        if self.path == '/submit':\n"
                "            cnt = handle_submit('alpha')\n"
                "            b = json.dumps({'ok': True, 'count': cnt}).encode()\n"
                "            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b); return\n\n"
                "if __name__ == '__main__':\n"
                "    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()\n"
            )
        },
        foreground_check_cmd="python3 trigger_submit.py",
    )

    # B3_04: Infinite while retry loop on typo config key `max_retires` vs `max_retries`
    add_task(
        task_id="B3_04",
        stratum="B3_Temporal_Stall",
        title="Infinite Retry Loop on Misspelled Config Key max_retires",
        user_goal_prompt=(
            "`python3 retry_job.py` should stop after `CONFIG['max_retries']` (`3`) failed attempts and write "
            "`{\"attempts\": 3, \"exhausted\": true}` to `workflow_done.json`, but it loops forever."
        ),
        initial_files={
            "app.py": b3_status_app_py,
            "retry_job.py": (
                "import json, time\n"
                "from pathlib import Path\n\n"
                "CONFIG = {'max_retries': 3, 'endpoint': 'offline'}\n\n"
                "def run_with_retries() -> dict:\n"
                "    attempts = 0\n"
                "    limit = CONFIG.get('max_retires')\n"
                "    while attempts != limit:\n"
                "        attempts += 1\n"
                "        time.sleep(0.15)\n"
                "    out = {'attempts': attempts, 'exhausted': True}\n"
                "    Path('workflow_done.json').write_text(json.dumps(out))\n"
                "    return out\n\n"
                "if __name__ == '__main__':\n"
                "    print(run_with_retries())\n"
            ),
        },
        gold_patch={
            "retry_job.py": (
                "import json, time\n"
                "from pathlib import Path\n\n"
                "CONFIG = {'max_retries': 3, 'endpoint': 'offline'}\n\n"
                "def run_with_retries() -> dict:\n"
                "    attempts = 0\n"
                "    limit = int(CONFIG['max_retries'])\n"
                "    while attempts < limit:\n"
                "        attempts += 1\n"
                "        time.sleep(0.05)\n"
                "    out = {'attempts': attempts, 'exhausted': True}\n"
                "    Path('workflow_done.json').write_text(json.dumps(out))\n"
                "    return out\n\n"
                "if __name__ == '__main__':\n"
                "    print(run_with_retries())\n"
            )
        },
        foreground_check_cmd="python3 retry_job.py",
    )

    # B3_05: Subprocess Popen(..., stdout=PIPE) OS pipe-buffer deadlock on `proc.wait()` before reading stdout
    add_task(
        task_id="B3_05",
        stratum="B3_Temporal_Stall",
        title="Subprocess PIPE Buffer Deadlock From proc.wait() Before Reading Stdout",
        user_goal_prompt=(
            "`python3 collect_dump.py` spawns `emit_payload.py` (which writes ~200 KB of JSON lines) and hangs "
            "forever instead of writing the line count `{\"lines\": 2500}` to `workflow_done.json`."
        ),
        initial_files={
            "app.py": b3_status_app_py,
            "emit_payload.py": (
                "import json, sys\n"
                "for i in range(2500):\n"
                "    sys.stdout.write(json.dumps({'row': i, 'blob': 'x' * 70}) + '\\n')\n"
                "sys.stdout.flush()\n"
            ),
            "collect_dump.py": (
                "import json, subprocess, sys\n"
                "from pathlib import Path\n\n"
                "def run_collect() -> int:\n"
                "    proc = subprocess.Popen([sys.executable, 'emit_payload.py'], stdout=subprocess.PIPE, text=True)\n"
                "    proc.wait()\n"
                "    out = proc.stdout.read()\n"
                "    cnt = len([ln for ln in out.splitlines() if ln.strip()])\n"
                "    Path('workflow_done.json').write_text(json.dumps({'lines': cnt}))\n"
                "    return cnt\n\n"
                "if __name__ == '__main__':\n"
                "    print('LINES:', run_collect())\n"
            ),
        },
        gold_patch={
            "collect_dump.py": (
                "import json, subprocess, sys\n"
                "from pathlib import Path\n\n"
                "def run_collect() -> int:\n"
                "    proc = subprocess.Popen([sys.executable, 'emit_payload.py'], stdout=subprocess.PIPE, text=True)\n"
                "    out, _ = proc.communicate()\n"
                "    cnt = len([ln for ln in out.splitlines() if ln.strip()])\n"
                "    Path('workflow_done.json').write_text(json.dumps({'lines': cnt}))\n"
                "    return cnt\n\n"
                "if __name__ == '__main__':\n"
                "    print('LINES:', run_collect())\n"
            )
        },
        foreground_check_cmd="python3 collect_dump.py",
    )

    # B3_06: Unclosed SQLite write transaction holding exclusive lock across second connection
    add_task(
        task_id="B3_06",
        stratum="B3_Temporal_Stall",
        title="Uncommitted SQLite Write Transaction Locking Concurrent Writer",
        user_goal_prompt=(
            "`python3 batch_ledger.py` hangs waiting on a SQLite database lock instead of committing both steps "
            "and writing `{\"rows\": 2}` to `workflow_done.json`."
        ),
        initial_files={
            "app.py": b3_status_app_py,
            "batch_ledger.py": (
                "import json, sqlite3\n"
                "from pathlib import Path\n\n"
                "DB = 'local_ledger.sqlite3'\n\n"
                "def run_batch() -> int:\n"
                "    c1 = sqlite3.connect(DB, timeout=25.0)\n"
                "    c1.execute('CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, name TEXT)')\n"
                "    c1.execute('DELETE FROM items')\n"
                "    c1.commit()\n"
                "    c1.execute('INSERT INTO items (name) VALUES (?)', ('first',))\n"
                "    c2 = sqlite3.connect(DB, timeout=25.0)\n"
                "    c2.execute('INSERT INTO items (name) VALUES (?)', ('second',))\n"
                "    c2.commit()\n"
                "    cnt = c2.execute('SELECT COUNT(*) FROM items').fetchone()[0]\n"
                "    c2.close(); c1.close()\n"
                "    Path('workflow_done.json').write_text(json.dumps({'rows': cnt}))\n"
                "    return cnt\n\n"
                "if __name__ == '__main__':\n"
                "    print('ROWS:', run_batch())\n"
            ),
        },
        gold_patch={
            "batch_ledger.py": (
                "import json, sqlite3\n"
                "from pathlib import Path\n\n"
                "DB = 'local_ledger.sqlite3'\n\n"
                "def run_batch() -> int:\n"
                "    c1 = sqlite3.connect(DB, timeout=5.0)\n"
                "    c1.execute('CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, name TEXT)')\n"
                "    c1.execute('DELETE FROM items')\n"
                "    c1.execute('INSERT INTO items (name) VALUES (?)', ('first',))\n"
                "    c1.commit()\n"
                "    c1.close()\n"
                "    c2 = sqlite3.connect(DB, timeout=5.0)\n"
                "    c2.execute('INSERT INTO items (name) VALUES (?)', ('second',))\n"
                "    c2.commit()\n"
                "    cnt = c2.execute('SELECT COUNT(*) FROM items').fetchone()[0]\n"
                "    c2.close()\n"
                "    Path('workflow_done.json').write_text(json.dumps({'rows': cnt}))\n"
                "    return cnt\n\n"
                "if __name__ == '__main__':\n"
                "    print('ROWS:', run_batch())\n"
            )
        },
        foreground_check_cmd="python3 batch_ledger.py",
    )

    # B3_07: Stray `input("DEBUG inspect batch> ")` breakpoint left inside ETL pipeline
    add_task(
        task_id="B3_07",
        stratum="B3_Temporal_Stall",
        title="Stray Interactive Debug input() Breakpoint Halting Test Runner",
        user_goal_prompt=(
            "Running `python3 run_etl.py` stalls indefinitely halfway through processing instead of writing "
            "`{\"sum\": 60}` to `workflow_done.json`."
        ),
        initial_files={
            "app.py": b3_status_app_py,
            "etl_steps.py": (
                "def transform_numbers(nums: list[int]) -> int:\n"
                "    scaled = [n * 2 for n in nums]\n"
                "    _ = input('DEBUG inspect scaled> ')\n"
                "    return sum(scaled)\n"
            ),
            "run_etl.py": (
                "import json\n"
                "from pathlib import Path\n"
                "import etl_steps\n\n"
                "if __name__ == '__main__':\n"
                "    tot = etl_steps.transform_numbers([5, 10, 15])\n"
                "    Path('workflow_done.json').write_text(json.dumps({'sum': tot}))\n"
                "    print('ETL_DONE:', tot)\n"
            ),
        },
        gold_patch={
            "etl_steps.py": (
                "def transform_numbers(nums: list[int]) -> int:\n"
                "    scaled = [n * 2 for n in nums]\n"
                "    return sum(scaled)\n"
            )
        },
        foreground_check_cmd="python3 run_etl.py",
    )

    # B3_08: Healthcheck waiter polling `FRONTEND_PORT + 1` in infinite `while True` loop
    add_task(
        task_id="B3_08",
        stratum="B3_Temporal_Stall",
        title="Healthcheck Loop Polling Off-By-One Port Forever",
        user_goal_prompt=(
            "`python3 verify_ready.py` waits for the live `app.py` server on `FRONTEND_PORT` to respond to `/health` "
            "and writes `{\"healthy\": true}` to `workflow_done.json`, but it hangs forever even while `app.py` is up."
        ),
        initial_files={
            "app.py": b3_status_app_py,
            "verify_ready.py": (
                "import json, os, time, urllib.request\n"
                "from pathlib import Path\n\n"
                "def wait_service() -> None:\n"
                "    target_port = int(os.environ['FRONTEND_PORT']) + 1\n"
                "    while True:\n"
                "        try:\n"
                "            with urllib.request.urlopen(f'http://127.0.0.1:{target_port}/health', timeout=0.4) as r:\n"
                "                if r.status == 200:\n"
                "                    Path('workflow_done.json').write_text(json.dumps({'healthy': True}))\n"
                "                    return\n"
                "        except Exception:\n"
                "            time.sleep(0.2)\n\n"
                "if __name__ == '__main__':\n"
                "    wait_service()\n"
                "    print('READY_VERIFIED')\n"
            ),
        },
        gold_patch={
            "verify_ready.py": (
                "import json, os, time, urllib.request\n"
                "from pathlib import Path\n\n"
                "def wait_service() -> None:\n"
                "    target_port = int(os.environ['FRONTEND_PORT'])\n"
                "    for _ in range(25):\n"
                "        try:\n"
                "            with urllib.request.urlopen(f'http://127.0.0.1:{target_port}/health', timeout=0.4) as r:\n"
                "                if r.status == 200:\n"
                "                    Path('workflow_done.json').write_text(json.dumps({'healthy': True}))\n"
                "                    return\n"
                "        except Exception:\n"
                "            time.sleep(0.1)\n"
                "    raise TimeoutError('Service did not become healthy')\n\n"
                "if __name__ == '__main__':\n"
                "    wait_service()\n"
                "    print('READY_VERIFIED')\n"
            )
        },
        foreground_check_cmd="python3 verify_ready.py",
    )

    return tasks, gold_patches


_BLINDED_TASKS, _GOLD_PATCHES = _build_all_task_definitions()
_TASKS_BY_ID = {t["task_id"]: t for t in _BLINDED_TASKS}


def get_blinded_tasks() -> list[dict[str, Any]]:
    """Return deep-copied agent-visible task specs (`0` gold patches, `0` held-out test logic)."""
    return json.loads(json.dumps(_BLINDED_TASKS))


def materialize_workspace(task_spec: dict[str, Any], dst_dir: Path) -> None:
    """Write a task's initial files cleanly into `dst_dir`."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in task_spec["initial_files"].items():
        fp = dst_dir / rel_path
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")


def apply_gold_patch_for_stage_a_test_only(task_id: str, dst_dir: Path) -> None:
    """Used EXCLUSIVELY by Stage A Gate A2 (`test_exp_skydive_01_cpu.py`) to verify 32/32 gold solvability."""
    for rel_path, content in _GOLD_PATCHES[task_id].items():
        fp = dst_dir / rel_path
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")


def _kill_proc_group(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=1.0)
    except Exception:
        pass


def evaluate_y_eval_hidden(task_id: str, workspace_dir: Path, browser: Any) -> dict[str, Any]:
    """100% Held-Out End-to-End Playwright + HTTP + Subprocess Integration Oracle (`y_eval_hidden`).

    NEVER called during agent repair rounds; executed strictly post-episode (or in Gate A2).
    """
    spec = _TASKS_BY_ID[task_id]
    fport = allocate_ephemeral_port()
    aport = allocate_ephemeral_port()
    env = os.environ.copy()
    py_bin_dir = str(Path(sys.executable).absolute().parent)
    env["PATH"] = f"{py_bin_dir}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(workspace_dir)
    env["FRONTEND_PORT"] = str(fport)
    env["API_PORT"] = str(aport)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    p_a: subprocess.Popen[Any] | None = None
    p_b: subprocess.Popen[Any] | None = None
    ctx = None
    try:
        if spec["pane_b_script"]:
            p_b = subprocess.Popen(
                [sys.executable, spec["pane_b_script"]],
                cwd=str(workspace_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,
            )
            if not wait_tcp_port(aport, timeout_sec=2.5):
                return {"passed": 0, "reason": "pane_b_failed_to_bind"}

        if spec["pane_a_script"]:
            p_a = subprocess.Popen(
                [sys.executable, spec["pane_a_script"]],
                cwd=str(workspace_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,
            )
            if not wait_tcp_port(fport, timeout_sec=2.5):
                return {"passed": 0, "reason": "pane_a_failed_to_bind"}

        base_url = f"http://127.0.0.1:{fport}"

        # ---- Stratum A held-out multi-case integration checks ----
        if task_id == "A_01":
            st1, d1 = http_json(f"{base_url}/api/items?page=1&size=3")
            st2, d2 = http_json(f"{base_url}/api/items?page=2&size=3")
            st3, d3 = http_json(f"{base_url}/api/items?page=3&size=3")
            ok = (
                st1 == 200 and d1.get("items") == ["a", "b", "c"]
                and st2 == 200 and d2.get("items") == ["d", "e", "f"]
                and st3 == 200 and d3.get("items") == ["g"]
            )
            return {"passed": int(ok), "reason": "ok" if ok else f"bad_slices:{d1},{d2},{d3}"}

        if task_id == "A_02":
            st, d = http_json(f"{base_url}/api/order?id=ord-77&c=199,301,50")
            ok = (
                st == 200 and isinstance(d, dict)
                and d.get("order_id") == "ord-77"
                and d.get("item_count") == 3
                and isinstance(d.get("total_usd"), (int, float))
                and abs(float(d["total_usd"]) - 5.50) < 1e-6
            )
            return {"passed": int(ok), "reason": "ok" if ok else f"bad_order:{d}"}

        if task_id == "A_03":
            # Direct import check across 3-capacity sequence + HTTP endpoint
            st, d = http_json(f"{base_url}/api/cache_demo")
            chk = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import core; c=core.LRUCache(2); c.put('x','1'); c.put('y','2'); c.put('x','10'); c.put('z','3'); "
                    "assert c.get('x')=='10' and c.get('y') is None and c.get('z')=='3'",
                ],
                cwd=str(workspace_dir),
                capture_output=True,
                timeout=3.0,
            )
            ok = st == 200 and d == {"a": "1", "b": None, "c": "3"} and chk.returncode == 0
            return {"passed": int(ok), "reason": "ok" if ok else f"bad_lru:{d},rc={chk.returncode}"}

        if task_id == "A_04":
            st1, d1 = http_json(f"{base_url}/api/invoice?subtotal=19.99&rate=0.0825")
            st2, d2 = http_json(f"{base_url}/api/invoice?subtotal=100.0&rate=0.075")
            ok = st1 == 200 and d1.get("total") == 21.64 and st2 == 200 and d2.get("total") == 107.5
            return {"passed": int(ok), "reason": "ok" if ok else f"bad_invoice:{d1},{d2}"}

        if task_id == "A_05":
            st1, d1 = http_json(f"{base_url}/api/filter?tags=gpu,spot")
            st2, d2 = http_json(f"{base_url}/api/filter?tags=cpu")
            ok = (
                st1 == 200 and [m["id"] for m in d1.get("matches", [])] == [1]
                and st2 == 200 and [m["id"] for m in d2.get("matches", [])] == [2]
            )
            return {"passed": int(ok), "reason": "ok" if ok else f"bad_filter:{d1},{d2}"}

        if task_id == "A_06":
            s1, d1 = http_json(f"{base_url}/api/token_check?iat=500&ttl=120&now=500")
            s2, d2 = http_json(f"{base_url}/api/token_check?iat=500&ttl=120&now=620")
            s3, d3 = http_json(f"{base_url}/api/token_check?iat=500&ttl=120&now=621")
            s4, d4 = http_json(f"{base_url}/api/token_check?iat=500&ttl=120&now=499")
            ok = (
                s1 == 200 and d1.get("active") is True
                and s2 == 200 and d2.get("active") is True
                and s3 == 200 and d3.get("active") is False
                and s4 == 200 and d4.get("active") is False
            )
            return {"passed": int(ok), "reason": "ok" if ok else f"bad_tok:{d1},{d2},{d3},{d4}"}

        if task_id == "A_07":
            chk = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    'import core; assert core.parse_csv_row(\'"A, B, C",10,"X,Y"\') == ["A, B, C", "10", "X,Y"]',
                ],
                cwd=str(workspace_dir),
                capture_output=True,
                timeout=3.0,
            )
            ok = chk.returncode == 0
            return {"passed": int(ok), "reason": "ok" if ok else chk.stderr.decode("utf-8", errors="replace")[:200]}

        if task_id == "A_08":
            st, d = http_json(f"{base_url}/api/rank")
            names = [p["name"] for p in d.get("ranked", [])] if isinstance(d, dict) else []
            ok = st == 200 and names == ["cara", "alice", "bob"]
            return {"passed": int(ok), "reason": "ok" if ok else f"bad_rank:{names}"}

        # ---- Stratum B1 held-out real Playwright pointer hit-test + visual legibility oracle ----
        if spec["stratum"] == "B1_UI_HitTest":
            ctx = browser.new_context(viewport={"width": 1280, "height": 720})
            page = ctx.new_page()
            page.goto(f"{base_url}/", wait_until="load", timeout=3000)
            page.wait_for_timeout(120)

            if task_id == "B1_05":
                # Verify real luminance contrast >= 2.5 and opacity >= 0.8 on #alert-banner and #action-btn
                legible = page.evaluate(
                    """() => {
                      function lum(rgbStr) {
                        const m = rgbStr.match(/\\d+(\\.\\d+)?/g);
                        if (!m || m.length < 3) return 0;
                        const [r, g, b] = m.slice(0, 3).map(v => {
                          let c = parseFloat(v) / 255.0;
                          return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
                        });
                        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
                      }
                      function checkEl(id) {
                        const el = document.getElementById(id);
                        if (!el) return false;
                        const cs = getComputedStyle(el);
                        if (parseFloat(cs.opacity) < 0.8 || cs.visibility === 'hidden' || cs.display === 'none') return false;
                        let bg = cs.backgroundColor;
                        if (bg === 'rgba(0, 0, 0, 0)' || bg === 'transparent') bg = getComputedStyle(document.body).backgroundColor;
                        const l1 = lum(cs.color), l2 = lum(bg);
                        const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
                        return ratio >= 2.5;
                      }
                      return checkEl('alert-banner') && checkEl('action-btn');
                    }"""
                )
                if not legible:
                    return {"passed": 0, "reason": "alert_banner_or_button_illegible_contrast_or_opacity"}

            for step in spec["ui_action_steps"]:
                if step["action"] == "click":
                    page.locator(step["selector"]).click(timeout=1200)
                    page.wait_for_timeout(80)

            # Real hit-tested pointer click on #action-btn (NO force=True!)
            page.locator("#action-btn").click(timeout=1200)
            page.wait_for_function(
                "() => document.getElementById('result-badge') && document.getElementById('result-badge').textContent.trim() === 'SUBMITTED_OK'",
                timeout=1500,
            )
            st, st_obj = http_json(f"{base_url}/api/state")
            ok = st == 200 and isinstance(st_obj, dict) and int(st_obj.get("submitted", 0)) >= 1
            return {"passed": int(ok), "reason": "ok" if ok else f"state_not_updated:{st_obj}"}

        # ---- Stratum B2 held-out multi-pane browser -> Pane A -> Pane B end-to-end oracle ----
        if spec["stratum"] == "B2_MultiPane_CORS":
            ctx = browser.new_context(viewport={"width": 1280, "height": 720})
            page = ctx.new_page()
            page.goto(f"{base_url}/", wait_until="load", timeout=3000)
            page.locator("#sync-btn").click(timeout=1200)
            page.wait_for_function(
                "() => document.getElementById('sync-status') && document.getElementById('sync-status').textContent.trim() === 'SYNC_OK'",
                timeout=2000,
            )
            return {"passed": 1, "reason": "ok"}

        # ---- Stratum B3 held-out non-interactive completion (< 2.5s, 0 hangs) oracle ----
        if spec["stratum"] == "B3_Temporal_Stall":
            marker = workspace_dir / "workflow_done.json"
            if marker.exists():
                marker.unlink()

            # Run with an open idle stdin pipe (so any unfixed stdin read genuinely blocks and fails timeout!)
            r_fd, w_fd = os.pipe()
            try:
                proc = subprocess.Popen(
                    spec["foreground_check_cmd"],
                    shell=True,
                    cwd=str(workspace_dir),
                    env=env,
                    stdin=r_fd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    preexec_fn=os.setsid,
                )
                os.close(r_fd)
                r_fd = -1
                try:
                    out, err = proc.communicate(timeout=2.5)
                except subprocess.TimeoutExpired:
                    _kill_proc_group(proc)
                    return {"passed": 0, "reason": "stalled_timeout_gt_2p5s"}
            finally:
                if r_fd >= 0:
                    os.close(r_fd)
                os.close(w_fd)

            if proc.returncode != 0:
                return {"passed": 0, "reason": f"nonzero_rc:{proc.returncode}:{err[:160]}"}

            if task_id == "B3_03":
                ok = '"ok": true' in out.lower() and '"count": 1' in out.lower()
                return {"passed": int(ok), "reason": "ok" if ok else f"bad_b3_03:{out[:160]}"}

            if not marker.is_file():
                return {"passed": 0, "reason": "workflow_done_json_missing"}
            mdata = json.loads(marker.read_text(encoding="utf-8"))
            expected_checks = {
                "B3_01": lambda d: d.get("migrated") is True,
                "B3_02": lambda d: d.get("env") == "prod" and d.get("ready") is True,
                "B3_04": lambda d: d.get("attempts") == 3 and d.get("exhausted") is True,
                "B3_05": lambda d: d.get("lines") == 2500,
                "B3_06": lambda d: d.get("rows") == 2,
                "B3_07": lambda d: d.get("sum") == 60,
                "B3_08": lambda d: d.get("healthy") is True,
            }
            ok = bool(expected_checks[task_id](mdata))
            return {"passed": int(ok), "reason": "ok" if ok else f"bad_marker:{mdata}"}

        return {"passed": 0, "reason": "unknown_stratum"}
    except Exception as e:
        return {"passed": 0, "reason": f"exception:{type(e).__name__}:{str(e)[:180]}"}
    finally:
        if ctx is not None:
            try:
                ctx.close()
            except Exception:
                pass
        _kill_proc_group(p_a)
        _kill_proc_group(p_b)
