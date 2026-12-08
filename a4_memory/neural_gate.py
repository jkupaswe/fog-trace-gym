"""Bitter-Lesson Zero-Formula Neural Sensory Gate (`a4_memory/neural_gate.py`).

Implements a minimal-inductive-bias sensory pipeline for Greenfield Experiment 2.2:
  - Fixed `W = 64` BPE token block partitioning (zero newline parsing, zero length features).
  - Single-pass frozen `Qwen/Qwen3-0.6B` chunked streaming ear caching:
      1. Raw `token_nlls` (float32),
      2. Per-block mean `token_nll` (`Arm C` raw-NLL baseline, zero formulas, zero training),
      3. Per-block mean mid-layer residual hidden state (`layer = L // 2`, fp16) for the
         read-only post-hoc cosine-drift diagnostic probe.
  - `RawNLLConvGate` (`Arm D`, 2,498 params, strictly zero hand-crafted sensory equations):
      * Strictly causal running standardization of raw 1D `token_nlls` (zero future leakage),
      * 2-layer 1D Causal ConvNet:
          `Conv1d(1 -> 16, k=9, d=1)` -> `GELU` -> `Conv1d(16 -> 16, k=9, d=4)` -> `GELU`
          -> `Conv1d(16 -> 1, k=1)` + learnable residual skip from standardized raw NLL,
      * Mean-pooled per `W = 64` BPE block into a scalar block logit `z_b`.
  - Fixed-budget Plackett-Luce top-`K` (`K = max(1, ceil(0.10 * num_blocks))`) selection
    with exact sequential log-probability and outcome-only GRPO (`R5`-safe: zero `lambda_ret`,
    zero conditional sparsity ramps, zero access to `inject_time` or span anomaly labels).

Supports both native PyTorch execution (when `torch` is installed, e.g., on Modal GPU) and
a bit-equivalent pure-Python implementation so all local CPU unit tests run cleanly without
external ML packages.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

DEFAULT_BLOCK_SIZE: int = 64
DEFAULT_KEEP_FRACTION: float = 0.10
DEFAULT_HIDDEN_CHANNELS: int = 16
DEFAULT_KERNEL_SIZE: int = 9
DEFAULT_DILATION_2: int = 4

_SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)
_GELU_COEFF: float = 0.044715


# ---------------------------------------------------------------------------
# Pure-Math Helpers (Zero Hand-Crafted Sensory Features)
# ---------------------------------------------------------------------------


def _gelu_scalar(x: float) -> float:
    """Exact tanh-approximation GELU matching `torch.nn.functional.gelu(..., approximate='tanh')`."""
    xc = max(-40.0, min(40.0, float(x)))
    inner = _SQRT_2_OVER_PI * (xc + _GELU_COEFF * xc * xc * xc)
    return 0.5 * xc * (1.0 + math.tanh(inner))


def _gelu_grad_scalar(x: float) -> float:
    """Exact derivative of tanh-approximation GELU."""
    xc = max(-40.0, min(40.0, float(x)))
    x2 = xc * xc
    inner = _SQRT_2_OVER_PI * (xc + _GELU_COEFF * x2 * xc)
    th = math.tanh(inner)
    sech2 = 1.0 - th * th
    d_inner = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_COEFF * x2)
    return 0.5 * (1.0 + th) + 0.5 * xc * sech2 * d_inner


def compute_keep_budget(num_blocks: int, keep_fraction: float = DEFAULT_KEEP_FRACTION) -> int:
    """Fixed top-`K` block budget `K = max(1, ceil(keep_fraction * num_blocks))`."""
    n = int(num_blocks)
    if n <= 0:
        return 0
    k = max(1, int(math.ceil(float(keep_fraction) * n)))
    return min(n, k)


def partition_token_nlls_into_blocks(
    token_nlls: Sequence[float],
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> list[tuple[int, int, float]]:
    """Partition 1D `token_nlls` into contiguous fixed `W`-token blocks (zero `\n` assumptions).

    Returns a list of `(tok_start, tok_end, mean_nll)` tuples.
    """
    w = max(1, int(block_size))
    n = len(token_nlls)
    if n == 0:
        return []
    blocks: list[tuple[int, int, float]] = []
    for start in range(0, n, w):
        end = min(n, start + w)
        seg = token_nlls[start:end]
        clean = [float(v) for v in seg if math.isfinite(float(v))]
        mean_v = (sum(clean) / len(clean)) if clean else 0.0
        blocks.append((start, end, float(mean_v)))
    return blocks


def causal_standardize_1d(token_nlls: Sequence[float], eps: float = 1e-4) -> list[float]:
    """Strictly causal running standardization of raw 1D `token_nlls`.

    At position `t`, `norm[t]` depends ONLY on `token_nlls[0..t]` (zero future leakage),
    so perturbing any token at `t > t_0` produces exact `0.0` change at `<= t_0`.
    """
    out: list[float] = []
    run_sum = 0.0
    run_sq = 0.0
    eps_f = float(eps)
    for idx, raw in enumerate(token_nlls):
        v = float(raw) if math.isfinite(float(raw)) else 0.0
        run_sum += v
        run_sq += v * v
        cnt = float(idx + 1)
        mu = run_sum / cnt
        var = max(0.0, (run_sq / cnt) - mu * mu)
        denom = math.sqrt(var + eps_f)
        z = (v - mu) / denom
        if z > 10.0:
            z = 10.0
        elif z < -10.0:
            z = -10.0
        out.append(float(z))
    return out


def causal_standardize_torch(x_1d: Any, eps: float = 1e-4) -> Any:
    """Strictly causal running standardization in PyTorch matching `causal_standardize_1d`."""
    import torch

    x = torch.nan_to_num(x_1d.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    t_len = int(x.shape[-1])
    if t_len == 0:
        return x
    counts = torch.arange(1, t_len + 1, dtype=torch.float32, device=x.device)
    run_sum = torch.cumsum(x, dim=-1)
    run_sq = torch.cumsum(x * x, dim=-1)
    mu = run_sum / counts
    var = torch.clamp((run_sq / counts) - mu * mu, min=0.0)
    z = (x - mu) / torch.sqrt(var + float(eps))
    return torch.clamp(z, min=-10.0, max=10.0)


# ---------------------------------------------------------------------------
# Cached 0.6B Single-Pass Sensory Output & Block Merging
# ---------------------------------------------------------------------------


@dataclass
class CachedEarCase:
    """Single-pass frozen `0.6B` ear output cached once per case."""

    case_id: str
    model_id: str
    num_tokens: int
    block_size: int
    num_blocks: int
    token_nlls: list[float]
    block_mean_nlls: list[float]
    block_token_spans: list[tuple[int, int]]
    block_char_spans: list[tuple[int, int]]
    block_hidden_states: Any  # np.ndarray (B, d) float16 or list[list[float]]
    prefill_tokens: int
    ear_wall_seconds: float
    ear_peak_cuda_memory_mb: float = 0.0
    ear_peak_cuda_reserved_mb: float = 0.0
    hidden_layer_index: int = -1

    def save(self, cache_dir: Path | str) -> Path:
        """Save metadata/NLLs as JSON and hidden states as compact `.npz` (or JSON fallback)."""
        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / f"{self.case_id}.ear.json"
        npz_path = out_dir / f"{self.case_id}.hidden.npz"

        hidden_format = "json"
        hidden_inline: list[list[float]] | None = None
        try:
            import numpy as np  # type: ignore[import-not-found]

            arr = np.asarray(self.block_hidden_states, dtype=np.float16)
            np.savez_compressed(npz_path, hidden=arr)
            hidden_format = "npz_fp16"
        except Exception:
            hidden_inline = [
                [round(float(v), 5) for v in row] for row in self.block_hidden_states
            ]

        payload: dict[str, Any] = {
            "schema": "bitter_lesson_ear_cache_v1",
            "case_id": self.case_id,
            "model_id": self.model_id,
            "num_tokens": int(self.num_tokens),
            "block_size": int(self.block_size),
            "num_blocks": int(self.num_blocks),
            "token_nlls": [round(float(v), 5) for v in self.token_nlls],
            "block_mean_nlls": [round(float(v), 6) for v in self.block_mean_nlls],
            "block_token_spans": [[int(a), int(b)] for a, b in self.block_token_spans],
            "block_char_spans": [[int(a), int(b)] for a, b in self.block_char_spans],
            "prefill_tokens": int(self.prefill_tokens),
            "ear_wall_seconds": round(float(self.ear_wall_seconds), 4),
            "ear_peak_cuda_memory_mb": round(float(self.ear_peak_cuda_memory_mb), 2),
            "ear_peak_cuda_reserved_mb": round(float(self.ear_peak_cuda_reserved_mb), 2),
            "hidden_layer_index": int(self.hidden_layer_index),
            "hidden_format": hidden_format,
        }
        if hidden_inline is not None:
            payload["block_hidden_states"] = hidden_inline

        meta_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, cache_dir: Path | str, case_id: str) -> CachedEarCase:
        """Load cached `0.6B` ear output from disk."""
        base = Path(cache_dir)
        meta_path = base / f"{case_id}.ear.json"
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        hidden_format = str(data.get("hidden_format", "json"))
        hidden: Any
        if hidden_format == "npz_fp16":
            import numpy as np  # type: ignore[import-not-found]

            npz_path = base / f"{case_id}.hidden.npz"
            with np.load(npz_path) as npz:
                hidden = npz["hidden"].astype(np.float16)
        else:
            hidden = [
                [float(v) for v in row] for row in data.get("block_hidden_states", [])
            ]
        return cls(
            case_id=str(data["case_id"]),
            model_id=str(data["model_id"]),
            num_tokens=int(data["num_tokens"]),
            block_size=int(data["block_size"]),
            num_blocks=int(data["num_blocks"]),
            token_nlls=[float(v) for v in data["token_nlls"]],
            block_mean_nlls=[float(v) for v in data["block_mean_nlls"]],
            block_token_spans=[(int(a), int(b)) for a, b in data["block_token_spans"]],
            block_char_spans=[(int(a), int(b)) for a, b in data["block_char_spans"]],
            block_hidden_states=hidden,
            prefill_tokens=int(data["prefill_tokens"]),
            ear_wall_seconds=float(data["ear_wall_seconds"]),
            ear_peak_cuda_memory_mb=float(data.get("ear_peak_cuda_memory_mb", 0.0)),
            ear_peak_cuda_reserved_mb=float(data.get("ear_peak_cuda_reserved_mb", 0.0)),
            hidden_layer_index=int(data.get("hidden_layer_index", -1)),
        )


def merge_selected_block_indices(selected_blocks: Sequence[int]) -> list[tuple[int, int]]:
    """Sort and merge contiguous block indices into inclusive `(b_start, b_end)` ranges."""
    unique_sorted = sorted({int(b) for b in selected_blocks if int(b) >= 0})
    if not unique_sorted:
        return []
    merged: list[tuple[int, int]] = []
    cur_s = unique_sorted[0]
    cur_e = unique_sorted[0]
    for b in unique_sorted[1:]:
        if b == cur_e + 1:
            cur_e = b
        else:
            merged.append((cur_s, cur_e))
            cur_s = b
            cur_e = b
    merged.append((cur_s, cur_e))
    return merged


def render_selected_blocks(
    stream_text: str,
    block_char_spans: Sequence[tuple[int, int]],
    selected_blocks: Sequence[int],
    *,
    max_chars: int | None = None,
) -> str:
    """Reconstruct chronological retained text from selected `W=64` BPE blocks.

    Adjacent blocks are merged seamlessly into a single slice without duplication;
    non-adjacent gaps are marked cleanly with `[... omitted ...]`.
    """
    n_blocks = len(block_char_spans)
    valid = [int(b) for b in selected_blocks if 0 <= int(b) < n_blocks]
    ranges = merge_selected_block_indices(valid)
    if not ranges:
        return ""

    # Convert block ranges to merged character spans
    char_ranges: list[tuple[int, int]] = []
    for b_s, b_e in ranges:
        c_s = min(block_char_spans[b][0] for b in range(b_s, b_e + 1))
        c_e = max(block_char_spans[b][1] for b in range(b_s, b_e + 1))
        if c_e <= c_s:
            continue
        if char_ranges and c_s <= char_ranges[-1][1]:
            char_ranges[-1] = (char_ranges[-1][0], max(char_ranges[-1][1], c_e))
        else:
            char_ranges.append((c_s, c_e))

    pieces: list[str] = []
    for idx, (c_s, c_e) in enumerate(char_ranges):
        chunk = stream_text[c_s:c_e]
        if idx > 0:
            pieces.append("\n[... omitted ...]\n")
        pieces.append(chunk)
    out = "".join(pieces).strip()
    if max_chars is not None and len(out) > int(max_chars):
        out = out[-int(max_chars) :]
    return out


# ---------------------------------------------------------------------------
# Single-Pass Frozen 0.6B Ear (HF Chunked Streaming + Pure-Python Mock)
# ---------------------------------------------------------------------------


def _locate_transformer_layers(model: Any) -> tuple[Any, int]:
    """Locate the transformer decoder block ModuleList for mid-layer residual hook."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for attr_chain in (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ):
        cur = base
        ok = True
        for attr in attr_chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            mid = len(cur) // 2
            return cur[mid], int(mid)
    raise RuntimeError("Unable to locate transformer decoder layers for mid-layer hidden-state hook.")


class HFChunkedNLLHiddenScorer:
    """Single-pass frozen `Qwen/Qwen3-0.6B` streaming ear caching `token_nlls` & mid-layer `h_b`.

    Streams arbitrary-length telemetry safely in overlapping windows (`window_tokens`,
    `stride_tokens`) inside `torch.inference_mode()` with strictly frozen weights (`R4`).
    """

    def __init__(
        self,
        *,
        model_id: str,
        model: Any,
        tokenizer: Any,
        block_size: int = DEFAULT_BLOCK_SIZE,
        window_tokens: int = 4096,
        stride_tokens: int = 3072,
        nll_chunk_size: int = 256,
    ) -> None:
        if stride_tokens <= 0 or stride_tokens > window_tokens:
            raise ValueError(
                f"stride_tokens ({stride_tokens}) must satisfy 0 < stride_tokens <= window_tokens ({window_tokens})"
            )
        self._model_id = str(model_id)
        self._model = model
        self._model.eval()
        self._tokenizer = tokenizer
        self._block_size = max(1, int(block_size))
        self._window_tokens = int(window_tokens)
        self._stride_tokens = int(stride_tokens)
        self._nll_chunk_size = max(1, int(nll_chunk_size))
        self._mid_layer, self._mid_layer_idx = _locate_transformer_layers(self._model)

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def block_size(self) -> int:
        return self._block_size

    def _chunked_ce(self, logits_2d: Any, targets_1d: Any) -> list[float]:
        import torch

        n = int(targets_1d.shape[0])
        if n == 0:
            return []
        out: list[float] = []
        for s in range(0, n, self._nll_chunk_size):
            e = min(n, s + self._nll_chunk_size)
            nll = torch.nn.functional.cross_entropy(
                logits_2d[s:e].float(),
                targets_1d[s:e],
                reduction="none",
            )
            out.extend(float(v) for v in nll.detach().cpu().tolist())
        return out

    def score_stream(self, case_id: str, stream_text: str) -> CachedEarCase:
        """Score `stream_text` in a single chunked pass through frozen `Qwen3-0.6B`."""
        import numpy as np  # type: ignore[import-not-found]
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        enc = self._tokenizer(
            stream_text,
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        all_ids = [int(t) for t in enc["input_ids"]]
        offsets_raw = enc["offset_mapping"]
        token_offsets = [(int(s), int(e)) for s, e in offsets_raw]
        total_tok = len(all_ids)
        if total_tok == 0:
            return CachedEarCase(
                case_id=str(case_id),
                model_id=self._model_id,
                num_tokens=0,
                block_size=self._block_size,
                num_blocks=0,
                token_nlls=[],
                block_mean_nlls=[],
                block_token_spans=[],
                block_char_spans=[],
                block_hidden_states=np.zeros((0, 1), dtype=np.float16),
                prefill_tokens=0,
                ear_wall_seconds=0.0,
                hidden_layer_index=self._mid_layer_idx,
            )

        device = next(self._model.parameters()).device
        w = self._block_size
        num_blocks = int(math.ceil(total_tok / float(w)))

        token_nlls: list[float] = [0.0] * total_tok
        block_hidden_sums: np.ndarray | None = None
        block_hidden_counts = np.zeros(num_blocks, dtype=np.int32)
        prefill_tokens = 0

        captured: list[Any] = []

        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h.detach())

        handle = self._mid_layer.register_forward_hook(_hook)
        try:
            scored_up_to = 0
            start = 0
            while start < total_tok:
                end = min(total_tok, start + self._window_tokens)
                chunk_ids = all_ids[start:end]
                prefill_tokens += len(chunk_ids)
                input_ids = torch.tensor([chunk_ids], dtype=torch.long, device=device)
                captured.clear()
                with torch.inference_mode():
                    outputs = self._model(input_ids=input_ids, use_cache=False)
                    logits = outputs.logits[0]  # (L, V)
                    h_raw = captured[-1]
                    h_mid = h_raw[0] if h_raw.ndim == 3 else h_raw  # (L, D)

                    # Only score newly covered tokens `[scored_up_to .. end - 1]`
                    local_new_start = max(0, scored_up_to - start)
                    if len(chunk_ids) >= 2:
                        # Token `j` (local index >= 1) is predicted by `logits[j - 1]`
                        nll_local_start = max(1, local_new_start)
                        if nll_local_start < len(chunk_ids):
                            seg_nlls = self._chunked_ce(
                                logits[nll_local_start - 1 : len(chunk_ids) - 1],
                                input_ids[0, nll_local_start : len(chunk_ids)],
                            )
                            for offset_i, nll_v in enumerate(seg_nlls):
                                glob_idx = start + nll_local_start + offset_i
                                token_nlls[glob_idx] = float(nll_v)

                    # Accumulate mid-layer hidden states per W=64 block for newly covered tokens
                    h_new = h_mid[local_new_start:].float().cpu().numpy()
                    if block_hidden_sums is None:
                        block_hidden_sums = np.zeros((num_blocks, h_new.shape[-1]), dtype=np.float32)
                    # Vectorized per-block accumulation
                    for local_pos in range(h_new.shape[0]):
                        glob_pos = start + local_new_start + local_pos
                        b_idx = glob_pos // w
                        block_hidden_sums[b_idx] += h_new[local_pos]
                        block_hidden_counts[b_idx] += 1

                    del outputs, logits, h_mid, h_new
                del input_ids
                captured.clear()
                scored_up_to = end
                if end >= total_tok:
                    break
                start = max(start + 1, end - (self._window_tokens - self._stride_tokens))
        finally:
            handle.remove()

        if block_hidden_sums is None:
            block_hidden_fp16 = np.zeros((num_blocks, 1), dtype=np.float16)
        else:
            denom = np.maximum(block_hidden_counts[:, None], 1).astype(np.float32)
            block_hidden_fp16 = (block_hidden_sums / denom).astype(np.float16)

        raw_blocks = partition_token_nlls_into_blocks(token_nlls, block_size=w)
        block_token_spans = [(a, b) for a, b, _ in raw_blocks]
        block_mean_nlls = [m for _, _, m in raw_blocks]
        block_char_spans: list[tuple[int, int]] = []
        for t_s, t_e in block_token_spans:
            c_starts = [token_offsets[i][0] for i in range(t_s, t_e) if token_offsets[i][1] > token_offsets[i][0]]
            c_ends = [token_offsets[i][1] for i in range(t_s, t_e) if token_offsets[i][1] > token_offsets[i][0]]
            if c_starts and c_ends:
                block_char_spans.append((min(c_starts), max(c_ends)))
            else:
                block_char_spans.append((0, 0))

        peak_alloc_mb = 0.0
        peak_res_mb = 0.0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_alloc_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            peak_res_mb = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
        wall_s = max(0.0, time.perf_counter() - t0)

        return CachedEarCase(
            case_id=str(case_id),
            model_id=self._model_id,
            num_tokens=int(total_tok),
            block_size=int(w),
            num_blocks=int(num_blocks),
            token_nlls=token_nlls,
            block_mean_nlls=block_mean_nlls,
            block_token_spans=block_token_spans,
            block_char_spans=block_char_spans,
            block_hidden_states=block_hidden_fp16,
            prefill_tokens=int(prefill_tokens),
            ear_wall_seconds=float(wall_s),
            ear_peak_cuda_memory_mb=float(peak_alloc_mb),
            ear_peak_cuda_reserved_mb=float(peak_res_mb),
            hidden_layer_index=int(self._mid_layer_idx),
        )


class MockChunkedNLLHiddenScorer:
    """Deterministic zero-dependency mock `0.6B` ear for fast local CPU tests (`R6`).

    Splits `stream_text` into whitespace/character pseudo-BPE tokens and assigns synthetic
    NLLs and hidden states strictly from local lexical entropy / novelty (zero ground-truth
    peeking).
    """

    def __init__(
        self,
        *,
        model_id: str = "mock-qwen3-0.6b",
        block_size: int = DEFAULT_BLOCK_SIZE,
        hidden_dim: int = 16,
    ) -> None:
        self._model_id = str(model_id)
        self._block_size = max(1, int(block_size))
        self._hidden_dim = max(4, int(hidden_dim))

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def block_size(self) -> int:
        return self._block_size

    def score_stream(self, case_id: str, stream_text: str) -> CachedEarCase:
        t0 = time.perf_counter()
        # Deterministic pseudo-BPE tokenization keeping exact character spans
        tokens: list[tuple[str, int, int]] = []
        i = 0
        n_ch = len(stream_text)
        while i < n_ch:
            if stream_text[i].isspace():
                j = i + 1
                while j < n_ch and stream_text[j].isspace():
                    j += 1
                tokens.append((stream_text[i:j], i, j))
                i = j
            else:
                j = i + 1
                while j < n_ch and (not stream_text[j].isspace()) and (j - i) < 6:
                    j += 1
                tokens.append((stream_text[i:j], i, j))
                i = j

        seen: dict[str, int] = {}
        token_nlls: list[float] = []
        tok_vecs: list[list[float]] = []
        for idx, (tok, _s, _e) in enumerate(tokens):
            cnt = seen.get(tok, 0)
            seen[tok] = cnt + 1
            if idx == 0:
                nll = 0.0
            else:
                # Novel tokens have higher NLL; repeated boilerplate decays quickly
                base = 3.2 / math.sqrt(float(cnt + 1))
                # Opening prefix naturally shows elevated NLL
                prefix_bump = 1.1 if idx < 24 else 0.0
                # High-entropy hex/digit substrings mimic UUID/trace-ID surprise
                alnum_mix = (
                    0.8
                    if (any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok))
                    else 0.0
                )
                nll = base + prefix_bump + alnum_mix
            token_nlls.append(float(nll))

            # Deterministic synthetic mid-layer vector depending only on token text
            h_hash = sum((k + 1) * ord(ch) for k, ch in enumerate(tok))
            vec = [
                math.sin(0.37 * (h_hash + d * 17)) + (0.4 if cnt == 0 else 0.0)
                for d in range(self._hidden_dim)
            ]
            tok_vecs.append(vec)

        w = self._block_size
        raw_blocks = partition_token_nlls_into_blocks(token_nlls, block_size=w)
        block_token_spans = [(a, b) for a, b, _ in raw_blocks]
        block_mean_nlls = [m for _, _, m in raw_blocks]
        block_char_spans = [
            (tokens[a][1], tokens[b - 1][2]) if b > a else (0, 0)
            for a, b in block_token_spans
        ]
        block_hidden: list[list[float]] = []
        for a, b in block_token_spans:
            denom = float(max(1, b - a))
            mean_v = [
                sum(tok_vecs[t][d] for t in range(a, b)) / denom
                for d in range(self._hidden_dim)
            ]
            block_hidden.append(mean_v)

        wall_s = max(0.0, time.perf_counter() - t0)
        return CachedEarCase(
            case_id=str(case_id),
            model_id=self._model_id,
            num_tokens=len(tokens),
            block_size=int(w),
            num_blocks=len(raw_blocks),
            token_nlls=token_nlls,
            block_mean_nlls=block_mean_nlls,
            block_token_spans=block_token_spans,
            block_char_spans=block_char_spans,
            block_hidden_states=block_hidden,
            prefill_tokens=len(tokens),
            ear_wall_seconds=float(wall_s),
            hidden_layer_index=14,
        )


# ---------------------------------------------------------------------------
# Arm D: Strictly Causal 1D ConvNet Gate (~2,498 params, Zero Hand-Crafted Equations)
# ---------------------------------------------------------------------------


class RawNLLConvGate:
    """Minimal-inductive-bias 1D Causal ConvNet over raw `token_nlls` (`2,498` params).

    Architecture (strictly zero hand-crafted sensory features):
      1. Strictly causal running standardization of raw 1D `token_nlls` `(1, 1, T)`
      2. `CausalConv1d(1 -> 16, kernel_size=9, dilation=1)` -> `GELU`
      3. `CausalConv1d(16 -> 16, kernel_size=9, dilation=4)` -> `GELU`
      4. `Conv1d(16 -> 1, kernel_size=1)` + learnable residual `skip_weight * x_norm`
      5. Mean-pool per `W = 64` BPE block -> scalar block logits `z_b`.

    Automatically uses PyTorch (`torch.nn.functional.conv1d` + autograd) when `torch` is
    available and falls back to a bit-equivalent pure-Python implementation otherwise.
    """

    def __init__(
        self,
        *,
        hidden_channels: int = DEFAULT_HIDDEN_CHANNELS,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        dilation2: int = DEFAULT_DILATION_2,
        block_size: int = DEFAULT_BLOCK_SIZE,
        conv1_w: list[list[list[float]]],
        conv1_b: list[float],
        conv2_w: list[list[list[float]]],
        conv2_b: list[float],
        head_w: list[list[list[float]]],
        head_b: list[float],
        skip_weight: float = 1.0,
    ) -> None:
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = int(kernel_size)
        self.dilation2 = int(dilation2)
        self.block_size = max(1, int(block_size))

        # Parameter shapes:
        #   conv1_w: (C, 1, K), conv1_b: (C,)
        #   conv2_w: (C, C, K), conv2_b: (C,)
        #   head_w:  (1, C, 1), head_b:  (1,)
        #   skip_weight: scalar float
        self.conv1_w = [[[float(v) for v in k_row] for k_row in c_row] for c_row in conv1_w]
        self.conv1_b = [float(v) for v in conv1_b]
        self.conv2_w = [[[float(v) for v in k_row] for k_row in c_row] for c_row in conv2_w]
        self.conv2_b = [float(v) for v in conv2_b]
        self.head_w = [[[float(v) for v in k_row] for k_row in c_row] for c_row in head_w]
        self.head_b = [float(v) for v in head_b]
        self.skip_weight = float(skip_weight)

    @classmethod
    def create_random(
        cls,
        *,
        seed: int = 42,
        hidden_channels: int = DEFAULT_HIDDEN_CHANNELS,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        dilation2: int = DEFAULT_DILATION_2,
        block_size: int = DEFAULT_BLOCK_SIZE,
        head_init_std: float = 0.01,
        skip_init: float = 1.0,
    ) -> RawNLLConvGate:
        """Initialize a compact causal 1D ConvNet starting cleanly near raw NLL."""
        rng = random.Random(int(seed))
        c = int(hidden_channels)
        k = int(kernel_size)

        std1 = math.sqrt(2.0 / float(1 * k))
        conv1_w = [[[rng.gauss(0.0, std1) for _ in range(k)]] for _ in range(c)]
        conv1_b = [0.0] * c

        std2 = math.sqrt(2.0 / float(c * k))
        conv2_w = [
            [[rng.gauss(0.0, std2) for _ in range(k)] for _ in range(c)]
            for _ in range(c)
        ]
        conv2_b = [0.0] * c

        head_w = [[[rng.gauss(0.0, float(head_init_std))] for _ in range(c)]]
        head_b = [0.0]

        return cls(
            hidden_channels=c,
            kernel_size=k,
            dilation2=int(dilation2),
            block_size=int(block_size),
            conv1_w=conv1_w,
            conv1_b=conv1_b,
            conv2_w=conv2_w,
            conv2_b=conv2_b,
            head_w=head_w,
            head_b=head_b,
            skip_weight=float(skip_init),
        )

    @property
    def num_parameters(self) -> int:
        c = self.hidden_channels
        k = self.kernel_size
        return (c * 1 * k + c) + (c * c * k + c) + (1 * c * 1 + 1) + 1

    def clone(self) -> RawNLLConvGate:
        return RawNLLConvGate.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "raw_nll_conv_gate_v1",
            "hidden_channels": self.hidden_channels,
            "kernel_size": self.kernel_size,
            "dilation2": self.dilation2,
            "block_size": self.block_size,
            "num_parameters": self.num_parameters,
            "conv1_w": self.conv1_w,
            "conv1_b": self.conv1_b,
            "conv2_w": self.conv2_w,
            "conv2_b": self.conv2_b,
            "head_w": self.head_w,
            "head_b": self.head_b,
            "skip_weight": self.skip_weight,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RawNLLConvGate:
        return cls(
            hidden_channels=int(data.get("hidden_channels", DEFAULT_HIDDEN_CHANNELS)),
            kernel_size=int(data.get("kernel_size", DEFAULT_KERNEL_SIZE)),
            dilation2=int(data.get("dilation2", DEFAULT_DILATION_2)),
            block_size=int(data.get("block_size", DEFAULT_BLOCK_SIZE)),
            conv1_w=data["conv1_w"],
            conv1_b=data["conv1_b"],
            conv2_w=data["conv2_w"],
            conv2_b=data["conv2_b"],
            head_w=data["head_w"],
            head_b=data["head_b"],
            skip_weight=float(data.get("skip_weight", 1.0)),
        )

    def save_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Path | str) -> RawNLLConvGate:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # --- Pure-Python Causal Forward & Exact Backward ---

    def forward_token_logits_python(
        self,
        token_nlls: Sequence[float],
    ) -> tuple[list[float], dict[str, Any]]:
        """Pure-Python strictly causal forward pass returning `(token_logits, cache)`."""
        t_len = len(token_nlls)
        c = self.hidden_channels
        k = self.kernel_size
        d2 = self.dilation2
        if t_len == 0:
            return [], {"t_len": 0}

        x_norm = causal_standardize_1d(token_nlls)

        # Layer 1: CausalConv1d(1 -> C, kernel_size=k, dilation=1)
        # Position t reads x_norm[t - (k - 1 - j)] for j in 0..k-1 (0 when index < 0)
        z1: list[list[float]] = [[0.0] * t_len for _ in range(c)]
        h1: list[list[float]] = [[0.0] * t_len for _ in range(c)]
        for oc in range(c):
            w_oc = self.conv1_w[oc][0]
            b_oc = self.conv1_b[oc]
            z1_oc = z1[oc]
            h1_oc = h1[oc]
            for t in range(t_len):
                acc = b_oc
                for j in range(k):
                    src = t - (k - 1 - j)
                    if src >= 0:
                        acc += w_oc[j] * x_norm[src]
                z1_oc[t] = acc
                h1_oc[t] = _gelu_scalar(acc)

        # Layer 2: CausalConv1d(C -> C, kernel_size=k, dilation=d2)
        z2: list[list[float]] = [[0.0] * t_len for _ in range(c)]
        h2: list[list[float]] = [[0.0] * t_len for _ in range(c)]
        for oc in range(c):
            w_oc = self.conv2_w[oc]
            b_oc = self.conv2_b[oc]
            z2_oc = z2[oc]
            h2_oc = h2[oc]
            for t in range(t_len):
                acc = b_oc
                for j in range(k):
                    src = t - (k - 1 - j) * d2
                    if src >= 0:
                        for ic in range(c):
                            acc += w_oc[ic][j] * h1[ic][src]
                z2_oc[t] = acc
                h2_oc[t] = _gelu_scalar(acc)

        # Head: Conv1d(C -> 1, kernel_size=1) + residual skip
        w_h = [self.head_w[0][ic][0] for ic in range(c)]
        b_h = self.head_b[0]
        sw = self.skip_weight
        tok_logits: list[float] = [0.0] * t_len
        for t in range(t_len):
            acc = b_h + sw * x_norm[t]
            for ic in range(c):
                acc += w_h[ic] * h2[ic][t]
            tok_logits[t] = acc

        cache = {
            "t_len": t_len,
            "x_norm": x_norm,
            "z1": z1,
            "h1": h1,
            "z2": z2,
            "h2": h2,
        }
        return tok_logits, cache

    def zero_grads(self) -> dict[str, Any]:
        c = self.hidden_channels
        k = self.kernel_size
        return {
            "conv1_w": [[[0.0] * k] for _ in range(c)],
            "conv1_b": [0.0] * c,
            "conv2_w": [[[0.0] * k for _ in range(c)] for _ in range(c)],
            "conv2_b": [0.0] * c,
            "head_w": [[[0.0] for _ in range(c)]],
            "head_b": [0.0],
            "skip_weight": 0.0,
        }

    def backward_from_block_grads_python(
        self,
        cache: Mapping[str, Any],
        d_block_logits: Sequence[float],
        grads: dict[str, Any],
    ) -> None:
        """Accumulate exact pure-Python gradients from block-level `dL/dz_b`."""
        t_len = int(cache.get("t_len", 0))
        if t_len == 0:
            return
        w = self.block_size
        c = self.hidden_channels
        k = self.kernel_size
        d2 = self.dilation2

        # Expand block gradients to token gradients via mean-pool backward
        d_tok = [0.0] * t_len
        for b_idx, d_b in enumerate(d_block_logits):
            if d_b == 0.0:
                continue
            ts = b_idx * w
            te = min(t_len, ts + w)
            if te <= ts:
                continue
            scale = float(d_b) / float(te - ts)
            for t in range(ts, te):
                d_tok[t] += scale

        x_norm: list[float] = cache["x_norm"]
        z1: list[list[float]] = cache["z1"]
        h1: list[list[float]] = cache["h1"]
        z2: list[list[float]] = cache["z2"]
        h2: list[list[float]] = cache["h2"]

        # Head + skip backward
        d_h2: list[list[float]] = [[0.0] * t_len for _ in range(c)]
        for t in range(t_len):
            dt = d_tok[t]
            if dt == 0.0:
                continue
            grads["head_b"][0] += dt
            grads["skip_weight"] += dt * x_norm[t]
            for ic in range(c):
                grads["head_w"][0][ic][0] += dt * h2[ic][t]
                d_h2[ic][t] += dt * self.head_w[0][ic][0]

        # Layer 2 backward (GELU + CausalConv1d dilation=d2)
        d_h1: list[list[float]] = [[0.0] * t_len for _ in range(c)]
        for oc in range(c):
            for t in range(t_len):
                dz2 = d_h2[oc][t] * _gelu_grad_scalar(z2[oc][t])
                if dz2 == 0.0:
                    continue
                grads["conv2_b"][oc] += dz2
                for j in range(k):
                    src = t - (k - 1 - j) * d2
                    if src >= 0:
                        for ic in range(c):
                            grads["conv2_w"][oc][ic][j] += dz2 * h1[ic][src]
                            d_h1[ic][src] += dz2 * self.conv2_w[oc][ic][j]

        # Layer 1 backward (GELU + CausalConv1d dilation=1)
        for oc in range(c):
            for t in range(t_len):
                dz1 = d_h1[oc][t] * _gelu_grad_scalar(z1[oc][t])
                if dz1 == 0.0:
                    continue
                grads["conv1_b"][oc] += dz1
                for j in range(k):
                    src = t - (k - 1 - j)
                    if src >= 0:
                        grads["conv1_w"][oc][0][j] += dz1 * x_norm[src]

    # --- PyTorch Execution Helpers (Used Automatically on Modal GPU / Torch Envs) ---

    def _to_torch_params(self, device: Any) -> dict[str, Any]:
        import torch

        return {
            "conv1_w": torch.tensor(self.conv1_w, dtype=torch.float32, device=device, requires_grad=True),
            "conv1_b": torch.tensor(self.conv1_b, dtype=torch.float32, device=device, requires_grad=True),
            "conv2_w": torch.tensor(self.conv2_w, dtype=torch.float32, device=device, requires_grad=True),
            "conv2_b": torch.tensor(self.conv2_b, dtype=torch.float32, device=device, requires_grad=True),
            "head_w": torch.tensor(self.head_w, dtype=torch.float32, device=device, requires_grad=True),
            "head_b": torch.tensor(self.head_b, dtype=torch.float32, device=device, requires_grad=True),
            "skip_weight": torch.tensor(self.skip_weight, dtype=torch.float32, device=device, requires_grad=True),
        }

    def _load_from_torch_params(self, params: Mapping[str, Any]) -> None:
        self.conv1_w = params["conv1_w"].detach().cpu().tolist()
        self.conv1_b = params["conv1_b"].detach().cpu().tolist()
        self.conv2_w = params["conv2_w"].detach().cpu().tolist()
        self.conv2_b = params["conv2_b"].detach().cpu().tolist()
        self.head_w = params["head_w"].detach().cpu().tolist()
        self.head_b = params["head_b"].detach().cpu().tolist()
        self.skip_weight = float(params["skip_weight"].detach().cpu().item())

    def forward_torch(
        self,
        token_nlls_1d: Any,
        params: Mapping[str, Any],
    ) -> tuple[Any, Any]:
        """Differentiable strictly causal forward pass in PyTorch returning `(tok_logits, block_logits)`."""
        import torch
        import torch.nn.functional as F

        t_len = int(token_nlls_1d.shape[-1])
        if t_len == 0:
            empty = token_nlls_1d.new_zeros((0,))
            return empty, empty

        x_norm = causal_standardize_torch(token_nlls_1d)
        x = x_norm.view(1, 1, t_len)

        pad1 = self.kernel_size - 1
        h1 = F.gelu(
            F.conv1d(F.pad(x, (pad1, 0)), params["conv1_w"], params["conv1_b"], dilation=1),
            approximate="tanh",
        )
        pad2 = (self.kernel_size - 1) * self.dilation2
        h2 = F.gelu(
            F.conv1d(
                F.pad(h1, (pad2, 0)),
                params["conv2_w"],
                params["conv2_b"],
                dilation=self.dilation2,
            ),
            approximate="tanh",
        )
        tok_logits = (
            F.conv1d(h2, params["head_w"], params["head_b"]).view(t_len)
            + params["skip_weight"] * x_norm
        )

        # Exact mean-pool per W=64 BPE block (handling final partial block exactly)
        w = self.block_size
        n_full = t_len // w
        rem = t_len % w
        parts: list[Any] = []
        if n_full > 0:
            parts.append(tok_logits[: n_full * w].view(n_full, w).mean(dim=-1))
        if rem > 0:
            parts.append(tok_logits[n_full * w :].mean().view(1))
        block_logits = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        return tok_logits, block_logits

    # --- Unified Inference API (Automatically Picks PyTorch or Pure-Python) ---

    def score_tokens_and_blocks(
        self,
        token_nlls: Sequence[float],
        *,
        force_python: bool = False,
    ) -> tuple[list[float], list[float]]:
        """Compute `(token_logits, block_logits)` for raw 1D `token_nlls`."""
        if not token_nlls:
            return [], []
        if not force_python:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
                with torch.no_grad():
                    params = self._to_torch_params(device)
                    x = torch.tensor(list(token_nlls), dtype=torch.float32, device=device)
                    tok_t, blk_t = self.forward_torch(x, params)
                    return (
                        [float(v) for v in tok_t.detach().cpu().tolist()],
                        [float(v) for v in blk_t.detach().cpu().tolist()],
                    )
            except ImportError:
                pass

        tok_logits, _ = self.forward_token_logits_python(token_nlls)
        w = self.block_size
        block_logits = [
            sum(tok_logits[s : min(len(tok_logits), s + w)])
            / float(min(len(tok_logits), s + w) - s)
            for s in range(0, len(tok_logits), w)
        ]
        return tok_logits, block_logits

    def score_blocks(
        self,
        token_nlls: Sequence[float],
        *,
        force_python: bool = False,
    ) -> list[float]:
        """Return scalar block logits `z_b` for each `W = 64` BPE block."""
        _, block_logits = self.score_tokens_and_blocks(token_nlls, force_python=force_python)
        return block_logits


def verify_conv_gate_strict_causality(
    gate: RawNLLConvGate,
    token_nlls: Sequence[float],
    *,
    perturb_start_idx: int | None = None,
    tol: float = 1e-6,
    force_python: bool = False,
) -> dict[str, Any]:
    """Verify perturbing `token_nlls[t >= t0]` produces `0.0` change in logits at `t < t0`."""
    n = len(token_nlls)
    if n < 4:
        raise ValueError("Need at least 4 tokens to verify causality.")
    t0 = (n // 2) if perturb_start_idx is None else int(perturb_start_idx)
    if not (1 <= t0 < n):
        raise ValueError(f"Invalid perturb_start_idx={t0} for length {n}")

    tok_a, blk_a = gate.score_tokens_and_blocks(token_nlls, force_python=force_python)
    perturbed = list(token_nlls)
    for i in range(t0, n):
        perturbed[i] = float(perturbed[i]) + 17.5 + 0.3 * float(i - t0)
    tok_b, blk_b = gate.score_tokens_and_blocks(perturbed, force_python=force_python)

    prefix_tok_diff = max(abs(tok_a[i] - tok_b[i]) for i in range(t0))
    prefix_blocks = t0 // gate.block_size
    prefix_blk_diff = (
        max(abs(blk_a[b] - blk_b[b]) for b in range(prefix_blocks)) if prefix_blocks > 0 else 0.0
    )
    passed = (prefix_tok_diff <= tol) and (prefix_blk_diff <= tol)
    return {
        "checked": True,
        "perturb_start_idx": int(t0),
        "prefix_blocks_checked": int(prefix_blocks),
        "max_prefix_token_diff": float(prefix_tok_diff),
        "max_prefix_block_diff": float(prefix_blk_diff),
        "tolerance": float(tol),
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# Pure-Python AdamW Optimizer for `RawNLLConvGate`
# ---------------------------------------------------------------------------


class ConvGateAdamW:
    """Pure-Python AdamW optimizer for `RawNLLConvGate` (used when PyTorch is unavailable)."""

    def __init__(
        self,
        gate: RawNLLConvGate,
        *,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_grad_norm: float = 1.0,
    ) -> None:
        self._gate = gate
        self._lr = float(lr)
        self._wd = float(weight_decay)
        self._b1 = float(beta1)
        self._b2 = float(beta2)
        self._eps = float(eps)
        self._max_gn = float(max_grad_norm)
        self._step = 0
        self._m = gate.zero_grads()
        self._v = gate.zero_grads()

    @staticmethod
    def _flatten_grads(g: Mapping[str, Any]) -> list[float]:
        out: list[float] = []
        for oc in g["conv1_w"]:
            for ic in oc:
                out.extend(ic)
        out.extend(g["conv1_b"])
        for oc in g["conv2_w"]:
            for ic in oc:
                out.extend(ic)
        out.extend(g["conv2_b"])
        for oc in g["head_w"]:
            for ic in oc:
                out.extend(ic)
        out.extend(g["head_b"])
        out.append(float(g["skip_weight"]))
        return out

    def step(self, grads: Mapping[str, Any], *, lr_override: float | None = None) -> float:
        flat = self._flatten_grads(grads)
        gn = math.sqrt(sum(v * v for v in flat))
        scale = (self._max_gn / gn) if (self._max_gn > 0.0 and gn > self._max_gn) else 1.0

        self._step += 1
        lr = self._lr if lr_override is None else float(lr_override)
        bc1 = 1.0 - (self._b1 ** self._step)
        bc2 = 1.0 - (self._b2 ** self._step)

        def _upd(val: float, g_val: float, m_val: float, v_val: float, decay: bool) -> tuple[float, float, float]:
            gs = g_val * scale
            m_new = self._b1 * m_val + (1.0 - self._b1) * gs
            v_new = self._b2 * v_val + (1.0 - self._b2) * gs * gs
            m_hat = m_new / bc1
            v_hat = v_new / bc2
            new_val = val - lr * (m_hat / (math.sqrt(v_hat) + self._eps) + (self._wd * val if decay else 0.0))
            return new_val, m_new, v_new

        c = self._gate.hidden_channels
        k = self._gate.kernel_size
        for oc in range(c):
            for j in range(k):
                nv, nm, nvv = _upd(
                    self._gate.conv1_w[oc][0][j],
                    grads["conv1_w"][oc][0][j],
                    self._m["conv1_w"][oc][0][j],
                    self._v["conv1_w"][oc][0][j],
                    True,
                )
                self._gate.conv1_w[oc][0][j] = nv
                self._m["conv1_w"][oc][0][j] = nm
                self._v["conv1_w"][oc][0][j] = nvv
            nv, nm, nvv = _upd(
                self._gate.conv1_b[oc],
                grads["conv1_b"][oc],
                self._m["conv1_b"][oc],
                self._v["conv1_b"][oc],
                False,
            )
            self._gate.conv1_b[oc] = nv
            self._m["conv1_b"][oc] = nm
            self._v["conv1_b"][oc] = nvv

        for oc in range(c):
            for ic in range(c):
                for j in range(k):
                    nv, nm, nvv = _upd(
                        self._gate.conv2_w[oc][ic][j],
                        grads["conv2_w"][oc][ic][j],
                        self._m["conv2_w"][oc][ic][j],
                        self._v["conv2_w"][oc][ic][j],
                        True,
                    )
                    self._gate.conv2_w[oc][ic][j] = nv
                    self._m["conv2_w"][oc][ic][j] = nm
                    self._v["conv2_w"][oc][ic][j] = nvv
            nv, nm, nvv = _upd(
                self._gate.conv2_b[oc],
                grads["conv2_b"][oc],
                self._m["conv2_b"][oc],
                self._v["conv2_b"][oc],
                False,
            )
            self._gate.conv2_b[oc] = nv
            self._m["conv2_b"][oc] = nm
            self._v["conv2_b"][oc] = nvv

        for ic in range(c):
            nv, nm, nvv = _upd(
                self._gate.head_w[0][ic][0],
                grads["head_w"][0][ic][0],
                self._m["head_w"][0][ic][0],
                self._v["head_w"][0][ic][0],
                True,
            )
            self._gate.head_w[0][ic][0] = nv
            self._m["head_w"][0][ic][0] = nm
            self._v["head_w"][0][ic][0] = nvv

        nv, nm, nvv = _upd(
            self._gate.head_b[0],
            grads["head_b"][0],
            self._m["head_b"][0],
            self._v["head_b"][0],
            False,
        )
        self._gate.head_b[0] = nv
        self._m["head_b"][0] = nm
        self._v["head_b"][0] = nvv

        nv, nm, nvv = _upd(
            self._gate.skip_weight,
            float(grads["skip_weight"]),
            float(self._m["skip_weight"]),
            float(self._v["skip_weight"]),
            False,
        )
        self._gate.skip_weight = nv
        self._m["skip_weight"] = nm
        self._v["skip_weight"] = nvv
        return float(gn)


# ---------------------------------------------------------------------------
# Fixed-Budget Plackett-Luce Top-K Selection & Outcome-Only GRPO (R5-Safe)
# ---------------------------------------------------------------------------


def select_top_k_deterministic(logits: Sequence[float], k: int) -> list[int]:
    """Deterministically select top-`k` block indices by descending logit (tie-break by index)."""
    n = len(logits)
    k_eff = min(n, max(0, int(k)))
    if k_eff == 0:
        return []
    ranked = sorted(range(n), key=lambda idx: (-float(logits[idx]), idx))
    return ranked[:k_eff]


def _logsumexp_list(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def plackett_luce_sample(
    logits: Sequence[float],
    k: int,
    *,
    temperature: float = 1.0,
    rng: random.Random | None = None,
) -> tuple[list[int], list[float], float]:
    """Sample `k` distinct block indices without replacement via Plackett-Luce `softmax(z / temp)`.

    Returns `(selected_indices, per_step_log_probs, total_log_prob)`.
    """
    n = len(logits)
    k_eff = min(n, max(0, int(k)))
    if k_eff == 0:
        return [], [], 0.0
    temp = max(1e-4, float(temperature))
    gen = rng if rng is not None else random.Random()

    remaining = list(range(n))
    scaled = [float(z) / temp for z in logits]
    selected: list[int] = []
    step_lps: list[float] = []

    for _ in range(k_eff):
        rem_u = [scaled[i] for i in remaining]
        lse = _logsumexp_list(rem_u)
        probs = [math.exp(u - lse) for u in rem_u]
        r = gen.random()
        cdf = 0.0
        chosen_pos = len(remaining) - 1
        for pos, p in enumerate(probs):
            cdf += p
            if r <= cdf:
                chosen_pos = pos
                break
        chosen_idx = remaining.pop(chosen_pos)
        selected.append(chosen_idx)
        step_lps.append(float(scaled[chosen_idx] - lse))

    return selected, step_lps, float(sum(step_lps))


def plackett_luce_log_prob_steps_python(
    logits: Sequence[float],
    selected_indices: Sequence[int],
    *,
    temperature: float = 1.0,
) -> tuple[list[float], list[list[float]]]:
    """Exact Plackett-Luce per-step log-probs & per-step softmax probs over remaining blocks."""
    n = len(logits)
    temp = max(1e-4, float(temperature))
    scaled = [float(z) / temp for z in logits]
    available = [True] * n
    step_lps: list[float] = []
    step_probs: list[list[float]] = []

    for chosen in selected_indices:
        c_idx = int(chosen)
        if not (0 <= c_idx < n) or not available[c_idx]:
            raise ValueError(f"Invalid or duplicate Plackett-Luce index {c_idx}")
        avail_indices = [i for i in range(n) if available[i]]
        lse = _logsumexp_list([scaled[i] for i in avail_indices])
        probs = [0.0] * n
        for i in avail_indices:
            probs[i] = math.exp(scaled[i] - lse)
        step_lps.append(float(scaled[c_idx] - lse))
        step_probs.append(probs)
        available[c_idx] = False
    return step_lps, step_probs


def plackett_luce_log_prob_steps_torch(
    logits_1d: Any,
    selected_indices: Sequence[int],
    *,
    temperature: float = 1.0,
) -> Any:
    """Vectorized differentiable Plackett-Luce per-step log-probs in PyTorch."""
    import torch

    k = len(selected_indices)
    n = int(logits_1d.shape[0])
    if k == 0:
        return logits_1d.new_zeros((0,))
    temp = max(1e-4, float(temperature))
    u = logits_1d / temp

    # Build (K, N) mask where row j masks out selected_indices[:j]
    mask = torch.zeros((k, n), dtype=torch.bool, device=logits_1d.device)
    for j in range(1, k):
        for prev in selected_indices[:j]:
            mask[j, int(prev)] = True

    u_mat = u.unsqueeze(0).expand(k, n).masked_fill(mask, float("-inf"))
    lse = torch.logsumexp(u_mat, dim=-1)
    idx_t = torch.tensor([int(i) for i in selected_indices], dtype=torch.long, device=logits_1d.device)
    return u[idx_t] - lse


def compute_diagnosis_outcome_reward(
    predicted_service_ranks: Sequence[str],
    root_cause_service: str,
) -> float:
    """Strictly verifiable end-to-end diagnosis outcome reward (`R5`).

    Returns:
      - `+1.0` if `root_cause_service` is rank 1 (`AC@1`),
      - `+0.5` if rank 2 or 3 (`AC@3`),
      - `+0.25` if rank 4 or 5 (`AC@5`),
      - `0.0` otherwise.
    """
    target = str(root_cause_service).strip().lower().split("_")[0].replace("-db", "")
    dedup: list[str] = []
    for raw in predicted_service_ranks:
        svc = str(raw).strip().lower().split("_")[0].replace("-db", "")
        if svc and svc not in dedup:
            dedup.append(svc)
    if target not in dedup:
        return 0.0
    rank = dedup.index(target) + 1
    if rank == 1:
        return 1.0
    if rank <= 3:
        return 0.5
    if rank <= 5:
        return 0.25
    return 0.0


@dataclass(frozen=True)
class PlackettLuceRollout:
    """Strictly outcome-only Plackett-Luce rollout record (`R5`-safe: zero span/timestamp labels)."""

    case_id: str
    selected_blocks: tuple[int, ...]
    old_step_log_probs: tuple[float, ...]
    reward: float
    ac1: bool
    ac3: bool
    ac5: bool


def plackett_luce_grpo_update(
    gate: RawNLLConvGate,
    case_token_nlls: Mapping[str, Sequence[float]],
    groups: Sequence[Sequence[PlackettLuceRollout]],
    *,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    temperature: float = 1.0,
    clip_eps: float = 0.2,
    beta_ent: float = 0.01,
    ppo_epochs: int = 2,
    python_optimizer: ConvGateAdamW | None = None,
    force_python: bool = False,
) -> dict[str, float]:
    """Perform outcome-only clipped GRPO over fixed-budget Plackett-Luce `K`-subset rollouts.

    Strictly `R5`-safe: reads ONLY `case_token_nlls`, `selected_blocks`, `old_step_log_probs`,
    and scalar verifiable diagnosis `reward`. Zero `lambda_ret`, zero conditional sparsity ramps,
    zero `inject_time` or ground-truth span labels.
    """
    active_groups: list[tuple[list[float], Sequence[PlackettLuceRollout]]] = []
    for grp in groups:
        if len(grp) < 2:
            continue
        rewards = [float(r.reward) for r in grp]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(max(0.0, var_r))
        if std_r < 1e-8:
            continue
        advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
        active_groups.append((advs, grp))

    if not active_groups:
        return {
            "active_groups": 0.0,
            "mean_grad_norm": 0.0,
            "mean_first_step_entropy": 0.0,
            "clip_fraction": 0.0,
        }

    n_active = len(active_groups)
    n_ppo = max(1, int(ppo_epochs))
    temp = max(1e-4, float(temperature))

    use_torch = False
    if not force_python:
        try:
            import torch  # noqa: F401

            use_torch = True
        except ImportError:
            use_torch = False

    if use_torch:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        params = gate._to_torch_params(device)
        opt = torch.optim.AdamW(list(params.values()), lr=float(lr), weight_decay=float(weight_decay))

        # Pre-stage tensors for cases present in active_groups
        case_tensors: dict[str, Any] = {}
        for _, grp in active_groups:
            cid = grp[0].case_id
            if cid not in case_tensors:
                case_tensors[cid] = torch.tensor(
                    list(case_token_nlls[cid]), dtype=torch.float32, device=device
                )

        tot_gn = 0.0
        tot_ent = 0.0
        ent_cnt = 0
        tot_clipped = 0
        tot_steps = 0

        for _ in range(n_ppo):
            opt.zero_grad()
            # Forward each unique active case once per PPO inner step
            case_logits: dict[str, Any] = {}
            for cid, x_t in case_tensors.items():
                _, blk_z = gate.forward_torch(x_t, params)
                case_logits[cid] = blk_z

            loss_terms: list[Any] = []
            for advs, grp in active_groups:
                cid = grp[0].case_id
                blk_z = case_logits[cid]
                g_size = len(grp)

                # Mild first-step Plackett-Luce entropy bonus (keeps exploration crisp without sparsity hacks)
                p0 = torch.softmax(blk_z / temp, dim=-1)
                ent0 = -(p0 * torch.log(torch.clamp(p0, min=1e-12))).sum()
                tot_ent += float(ent0.detach().cpu().item())
                ent_cnt += 1

                for adv, ro in zip(advs, grp):
                    k_len = len(ro.selected_blocks)
                    if k_len == 0:
                        continue
                    new_lps = plackett_luce_log_prob_steps_torch(
                        blk_z, ro.selected_blocks, temperature=temp
                    )
                    old_lps = torch.tensor(
                        list(ro.old_step_log_probs), dtype=torch.float32, device=device
                    )
                    ratios = torch.exp(torch.clamp(new_lps - old_lps, min=-20.0, max=20.0))
                    surr1 = ratios * float(adv)
                    surr2 = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * float(adv)
                    pg_loss = -torch.minimum(surr1, surr2).mean()
                    loss_terms.append(pg_loss / float(n_active * g_size))

                    with torch.no_grad():
                        clipped = (ratios > 1.0 + clip_eps) | (ratios < 1.0 - clip_eps)
                        tot_clipped += int(clipped.sum().item())
                        tot_steps += k_len

                if beta_ent > 0.0:
                    loss_terms.append((-float(beta_ent) * ent0) / float(n_active))

            if loss_terms:
                total_loss = torch.stack(loss_terms).sum()
                total_loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(list(params.values()), max_norm=1.0).item())
                opt.step()
                tot_gn += gn

        gate._load_from_torch_params(params)
        return {
            "active_groups": float(n_active),
            "mean_grad_norm": float(tot_gn / n_ppo),
            "mean_first_step_entropy": float(tot_ent / max(1, ent_cnt)),
            "clip_fraction": float(tot_clipped / max(1, tot_steps)),
        }

    # --- Pure-Python Fallback (Exact Same Objective & Analytical Gradients) ---
    opt_py = (
        python_optimizer
        if python_optimizer is not None
        else ConvGateAdamW(gate, lr=lr, weight_decay=weight_decay, max_grad_norm=1.0)
    )
    tot_gn = 0.0
    tot_ent = 0.0
    ent_cnt = 0
    tot_clipped = 0
    tot_steps = 0

    for _ in range(n_ppo):
        grads = gate.zero_grads()
        for advs, grp in active_groups:
            cid = grp[0].case_id
            raw_nlls = case_token_nlls[cid]
            tok_z, cache = gate.forward_token_logits_python(raw_nlls)
            w = gate.block_size
            blk_z = [
                sum(tok_z[s : min(len(tok_z), s + w)]) / float(min(len(tok_z), s + w) - s)
                for s in range(0, len(tok_z), w)
            ]
            n_b = len(blk_z)
            d_blk = [0.0] * n_b
            g_size = len(grp)

            # First-step softmax & entropy gradient
            scaled = [z / temp for z in blk_z]
            lse0 = _logsumexp_list(scaled)
            p0 = [math.exp(u - lse0) for u in scaled]
            log_p0 = [u - lse0 for u in scaled]
            ent0 = -sum(p * lp for p, lp in zip(p0, log_p0) if p > 0.0)
            tot_ent += ent0
            ent_cnt += 1
            if beta_ent > 0.0:
                # d(-beta_ent * H)/dz_i = (beta_ent / temp) * p_i * (log p_i + H)
                coeff_e = float(beta_ent) / (float(n_active) * temp)
                for i in range(n_b):
                    d_blk[i] += coeff_e * p0[i] * (log_p0[i] + ent0)

            for adv, ro in zip(advs, grp):
                k_len = len(ro.selected_blocks)
                if k_len == 0:
                    continue
                new_lps, step_probs = plackett_luce_log_prob_steps_python(
                    blk_z, ro.selected_blocks, temperature=temp
                )
                w_step = 1.0 / float(n_active * g_size * k_len)
                for j, (b_chosen, new_lp, old_lp, probs_j) in enumerate(
                    zip(ro.selected_blocks, new_lps, ro.old_step_log_probs, step_probs)
                ):
                    tot_steps += 1
                    ratio = math.exp(max(-20.0, min(20.0, new_lp - float(old_lp))))
                    unclipped = (
                        (adv >= 0.0 and ratio <= 1.0 + clip_eps)
                        or (adv < 0.0 and ratio >= 1.0 - clip_eps)
                    )
                    if not unclipped:
                        tot_clipped += 1
                        continue
                    # d(-ratio * adv) / d(new_lp) = -ratio * adv
                    # d(new_lp) / dz_m = (1[m == b_chosen] - probs_j[m]) / temp
                    scale_j = (-w_step * ratio * float(adv)) / temp
                    for m in range(n_b):
                        if probs_j[m] != 0.0 or m == b_chosen:
                            ind = 1.0 if m == b_chosen else 0.0
                            d_blk[m] += scale_j * (ind - probs_j[m])

            gate.backward_from_block_grads_python(cache, d_blk, grads)

        gn = opt_py.step(grads, lr_override=lr)
        tot_gn += gn

    return {
        "active_groups": float(n_active),
        "mean_grad_norm": float(tot_gn / n_ppo),
        "mean_first_step_entropy": float(tot_ent / max(1, ent_cnt)),
        "clip_fraction": float(tot_clipped / max(1, tot_steps)),
    }


# ---------------------------------------------------------------------------
# Read-Only Zero-Training 0.6B Hidden-State Cosine-Drift Diagnostic Probe
# ---------------------------------------------------------------------------


def compute_hidden_cosine_drift_scores(block_hidden_states: Any) -> list[float]:
    """Compute strictly causal zero-training cosine-drift score `1 - cos(h_b, mean(h_{<b}))`.

    Used strictly in Step 2 post-hoc representation forensics to test whether `0.6B` mid-layer
    residual hidden states carry signal that 1D scalar `token_nll` misses (zero training,
    zero hand-crafted spectral equations).
    """
    try:
        import numpy as np  # type: ignore[import-not-found]

        h = np.asarray(block_hidden_states, dtype=np.float32)
        if h.ndim != 2 or h.shape[0] == 0:
            return []
        n_b = int(h.shape[0])
        scores = [0.0] * n_b
        run_sum = h[0].copy()
        for b in range(1, n_b):
            mu = run_sum / float(b)
            hb = h[b]
            denom = float(np.linalg.norm(hb) * np.linalg.norm(mu))
            cos_sim = float(np.dot(hb, mu) / denom) if denom > 1e-12 else 1.0
            cos_sim = max(-1.0, min(1.0, cos_sim))
            scores[b] = float(1.0 - cos_sim)
            run_sum += hb
        return scores
    except Exception:
        rows = [[float(v) for v in row] for row in block_hidden_states]
        n_b = len(rows)
        if n_b == 0:
            return []
        d = len(rows[0])
        scores = [0.0] * n_b
        run_sum = list(rows[0])
        for b in range(1, n_b):
            mu = [run_sum[k] / float(b) for k in range(d)]
            hb = rows[b]
            dot = sum(hb[k] * mu[k] for k in range(d))
            nh = math.sqrt(sum(v * v for v in hb))
            nm = math.sqrt(sum(v * v for v in mu))
            denom = nh * nm
            cos_sim = (dot / denom) if denom > 1e-12 else 1.0
            cos_sim = max(-1.0, min(1.0, cos_sim))
            scores[b] = float(1.0 - cos_sim)
            for k in range(d):
                run_sum[k] += hb[k]
        return scores


__all__ = [
    "CachedEarCase",
    "ConvGateAdamW",
    "DEFAULT_BLOCK_SIZE",
    "DEFAULT_DILATION_2",
    "DEFAULT_HIDDEN_CHANNELS",
    "DEFAULT_KEEP_FRACTION",
    "DEFAULT_KERNEL_SIZE",
    "HFChunkedNLLHiddenScorer",
    "MockChunkedNLLHiddenScorer",
    "PlackettLuceRollout",
    "RawNLLConvGate",
    "causal_standardize_1d",
    "causal_standardize_torch",
    "compute_diagnosis_outcome_reward",
    "compute_hidden_cosine_drift_scores",
    "compute_keep_budget",
    "merge_selected_block_indices",
    "partition_token_nlls_into_blocks",
    "plackett_luce_grpo_update",
    "plackett_luce_log_prob_steps_python",
    "plackett_luce_log_prob_steps_torch",
    "plackett_luce_sample",
    "render_selected_blocks",
    "select_top_k_deterministic",
    "verify_conv_gate_strict_causality",
]
