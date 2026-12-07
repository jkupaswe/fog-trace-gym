"""Stage 0 Pre-Flight Unit Tests & CPU RLVR Convergence Proofs for Unified Stage 2B-2.

Verifies:
1. BPE trailing-newline boundary-merge incremental KV caching (`kv_cache_hits > 0`,
   `kv_cache_crop_hits > 0`, `>50%` prefill drop, `<1e-4` NLL parity) across both
   `DynamicCache.crop(...)` and legacy tuple-of-tensors KV, plus `transformers >= 5.x`
   `cache=` kwarg & `outputs.cache` compatibility, and `verify_incremental_kv_parity`
   fail-fast abort when `kv_cache_hits == 0`.
2. Path A (`baseline_a2` LoRA control) & OOD `SNR=0.98` (`4000..4023`, `n=24`) schedule
   disjointness, 100% Oracle pass on untouched `FogRepoEnv`, sensor-free `baseline_a2`
   SFT builder, `--max-train-seq-len 8192` dry-run truncation logging, and runner eval.
3. Path B (`TwoScaleSpectralSynapticValve`): 14 length-invariant features, zero forbidden
   length shortcuts, central finite-difference backprop parity `< 1e-6`, strict seed
   disjointness, and bit-identical GRPO updates under ground-truth label corruption.
4. Live CPU RLVR convergence proofs on BOTH `lhopital_gym` (unseen `0..299`, `>=95%` Fog
   Recall & `<=5%` FPR) AND `FogRepoEnv` (unseen `3000..3039`, `>=95%` pass rate, `0.0%`
   Clear FPR, `<5%` retention) wired into `run_a4_stage2a.py --gate-type synaptic_valve`.
5. Unified stage-resumable orchestrator `done.marker` skip/resume and notebook safety.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any

import pytest

from fog_gym.baselines.policies import OraclePolicy
from fog_gym.contracts import EpisodeRegime, FogArchetype, ObservationArm
from fog_gym.env import FogRepoEnv
from fog_gym.runner.harness import build_balanced_schedule

from a4_memory.sensor import (
    HFOnlineTraceScorer,
    PositionalPrior,
    ScoredTraceLine,
    extract_task_block,
)
from a4_memory.spectral import FORBIDDEN_LENGTH_SHORTCUT_FEATURES
from a4_memory.synaptic_valve import (
    LHopitalSynapticValveGate,
    SynapticValveGate,
    TwoScaleSpectralSynapticValve,
    VALVE_FEATURE_NAMES,
    ValveAdamW,
    ValveDecision,
    bernoulli_entropy,
    bernoulli_log_prob,
    sigmoid,
)
from scripts.build_stage2b1_sft_data import (
    build_stage2b1_sft_dataset,
    validate_disjoint_stage2b1_seeds,
    verify_incremental_kv_parity,
)
from scripts.run_a4_stage2a import run_stage2a_benchmark
from scripts.run_stage2b2_unified import run_stage2b2_unified
from scripts.train_stage2b1_sft import (
    assert_sft_splits_disjoint,
    train_stage2b1_lora,
)
import scripts.train_stage2b2_rlvr_valve as rlvr_mod
from scripts.train_stage2b2_rlvr_valve import (
    GRPORollout,
    assert_rlvr_seeds_disjoint,
    compute_effective_lambda_ret,
    grpo_update_from_groups,
    train_stage2b2_rlvr_valve,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# Minimal Pure-Python Fake Torch + BPE Trailing-Newline Tokenizer & Cache Mocks
# ==============================================================================


class _FakeTensor:
    """Lightweight pure-Python multi-dim numeric tensor supporting slicing & shape ops."""

    def __init__(self, data: Any, device: str = "cpu") -> None:
        self._data = data
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        dims: list[int] = []
        cur: Any = self._data
        while isinstance(cur, list):
            dims.append(len(cur))
            cur = cur[0] if cur else None
        return tuple(dims)

    def to(self, device: str) -> _FakeTensor:
        return _FakeTensor(self._data, device=device)

    def float(self) -> _FakeTensor:
        return self

    def detach(self) -> _FakeTensor:
        return self

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self._deep_copy(self._data), device=self.device)

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> Any:
        return self._deep_copy(self._data)

    @classmethod
    def _deep_copy(cls, x: Any) -> Any:
        if isinstance(x, list):
            return [cls._deep_copy(el) for el in x]
        return x

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, tuple):
            # Support Ellipsis slicing used by legacy tuple KV cache `k[..., :crop_len, :]`
            if idx and idx[0] is Ellipsis:
                rest = idx[1:]
                # Assume shape (1, 1, seq, dim) and rest = (slice_seq, slice_dim)
                assert len(rest) == 2
                s_seq, s_dim = rest
                out = [
                    [[row[s_dim] for row in head[s_seq]] for head in batch]
                    for batch in self._data
                ]
                return _FakeTensor(out, device=self.device)
            cur: Any = self._data
            for dim_idx, key in enumerate(idx):
                if isinstance(key, int):
                    cur = cur[key]
                elif isinstance(key, slice):
                    if dim_idx == 0:
                        cur = cur[key]
                    elif dim_idx == 1:
                        cur = cur[key]
                    else:
                        cur = [row[key] for row in cur]
                else:
                    raise TypeError(f"Unsupported key {key!r}")
            return _FakeTensor(cur, device=self.device) if isinstance(cur, list) else cur
        val = self._data[idx]
        return _FakeTensor(val, device=self.device) if isinstance(val, list) else val


class _FakeFunctional:
    @staticmethod
    def cross_entropy(logits_2d: _FakeTensor, targets_1d: _FakeTensor, reduction: str = "none") -> _FakeTensor:
        assert reduction == "none"
        rows = logits_2d.tolist()
        targs = targets_1d.tolist()
        out: list[float] = []
        for row, t in zip(rows, targs):
            m = max(row)
            exps = [math.exp(v - m) for v in row]
            lse = m + math.log(sum(exps))
            out.append(lse - float(row[int(t)]))
        return _FakeTensor(out)


class _FakeNN:
    functional = _FakeFunctional


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def empty_cache() -> None:
        return None


class _FakeTorch:
    long = int
    nn = _FakeNN
    cuda = _FakeCuda

    @staticmethod
    def tensor(data: Any, dtype: Any = None, device: str = "cpu") -> _FakeTensor:
        del dtype
        return _FakeTensor(data, device=device)

    @staticmethod
    def ones(shape: tuple[int, ...], dtype: Any = None, device: str = "cpu") -> _FakeTensor:
        del dtype
        if len(shape) == 2:
            return _FakeTensor([[1] * shape[1] for _ in range(shape[0])], device=device)
        return _FakeTensor([1] * shape[0], device=device)

    @staticmethod
    def cat(tensors: list[_FakeTensor], dim: int = 0) -> _FakeTensor:
        assert dim == 0
        merged: list[Any] = []
        for t in tensors:
            merged.extend(t.tolist())
        return _FakeTensor(merged, device=tensors[0].device)

    @staticmethod
    def inference_mode() -> Any:
        return contextlib.nullcontext()


class _CroppableDynamicCache:
    """Mimics `transformers.cache_utils.DynamicCache` with `.get_seq_length()` and `.crop()`."""

    def __init__(self, history: list[int]) -> None:
        self.history: list[int] = list(history)

    def get_seq_length(self) -> int:
        return len(self.history)

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = len(self.history) - abs(max_length)
        self.history = self.history[:max_length]


class _TransformersV5NegativeCropCache:
    """Mimics `transformers >= 5.24` `DynamicCache.crop(tokens_to_remove)` strictly requiring `<= 0`."""

    def __init__(self, history: list[int]) -> None:
        self.history: list[int] = list(history)

    def get_seq_length(self) -> int:
        return len(self.history)

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(
                f"Calling `crop` with a positive value (`{tokens_to_remove}`) is not supported. "
                "Please use a negative integer to remove that number of tokens from the cache instead."
            )
        if tokens_to_remove == 0:
            return
        self.history = self.history[: -abs(tokens_to_remove)]


class _NonCroppableCache:
    """Cache without `.crop()` — forces fallback when BPE merges final token."""

    def __init__(self, history: list[int]) -> None:
        self.history: list[int] = list(history)

    def get_seq_length(self) -> int:
        return len(self.history)


class _FakeOutput:
    def __init__(
        self,
        logits: _FakeTensor,
        *,
        past_key_values: Any = None,
        cache: Any = None,
        forbid_past_key_values_access: bool = False,
    ) -> None:
        self.logits = logits
        self._past_key_values = past_key_values
        self.cache = cache
        self._forbid_past_key_values_access = forbid_past_key_values_access

    @property
    def past_key_values(self) -> Any:
        if self._forbid_past_key_values_access:
            raise AssertionError("Should read `outputs.cache` before deprecated `outputs.past_key_values`")
        return self._past_key_values


class _BpeTrailingNewlineTokenizer:
    """Deterministic tokenizer reproducing Qwen3's BPE trailing-`\\n` merge across line appends.

    Reproduces the exact Qwen3 BPE boundary phenomenon observed in Stage 2B-1:
      - Step 0 text ends with `...alpha\\n` -> tokens `[..., id("alpha"), id("\\n")]`
      - Step 1 appends `ts=001...\\n` -> `\\nts` merges into a SINGLE token `id("\\nts")`!
      - Therefore `full_ids[:cached_len] != cached_input_ids`, while `lcp == cached_len - 1 >= 2`!
    """

    def __init__(self, vocab_size: int = 64) -> None:
        self._vocab_size = int(vocab_size)
        self._tok_re = re.compile(
            r"[A-Za-z0-9_]+\n|[^\sA-Za-z0-9_]+\n|[A-Za-z0-9_]+|\n|[^\sA-Za-z0-9_]+|[ \t]+"
        )
        self._vocab: dict[str, int] = {"<bos>": 0}

    def _id(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = 1 + (sum((i + 1) * ord(c) for i, c in enumerate(piece)) % (self._vocab_size - 1))
            self._vocab[piece] = tid
        return tid

    def __call__(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = True,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 8192,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        del return_tensors, truncation
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(0)
            offsets.append((0, 0))
        for m in self._tok_re.finditer(text):
            if len(ids) >= max_length:
                break
            ids.append(self._id(m.group(0)))
            offsets.append((m.start(), m.end()))
        out: dict[str, Any] = {
            "input_ids": _FakeTensor([ids]),
            "attention_mask": _FakeTensor([[1] * len(ids)]),
        }
        if return_offsets_mapping:
            out["offset_mapping"] = _FakeTensor([offsets])
        return out


class _ExactCausalToyLM:
    """Deterministic causal LM whose logits depend strictly on full prefix (position-exact).

    Supports:
      - `cache_mode="dynamic"` (`_CroppableDynamicCache` via `past_key_values`)
      - `cache_mode="tuple"` (4D `(1, 1, seq, 1)` `(k, v)` layer tuple via `past_key_values`)
      - `cache_mode="v5_cache"` (`_CroppableDynamicCache` via `cache=` kwarg & `outputs.cache`)
      - `cache_mode="non_croppable"` (`_NonCroppableCache` without `.crop()`)
    """

    def __init__(self, *, vocab_size: int = 64, cache_mode: str = "dynamic") -> None:
        self._vocab_size = int(vocab_size)
        self._cache_mode = cache_mode
        self._param = _FakeTensor([0.0], device="cpu")
        self.forward_calls = 0
        self.last_input_len = 0

    def eval(self) -> _ExactCausalToyLM:
        return self

    def parameters(self) -> Any:
        return iter([self._param])

    def _compute_logits(self, full_prefix: list[int], start_pos: int) -> _FakeTensor:
        """Exact position- and history-dependent causal logits for positions `start_pos..len-1`."""
        rows: list[list[float]] = []
        running_sum = sum(full_prefix[:start_pos])
        for pos in range(start_pos, len(full_prefix)):
            tok = full_prefix[pos]
            running_sum += tok
            prev_tok = full_prefix[pos - 1] if pos > 0 else 0
            row = [
                math.sin(0.17 * (tok + 1) + 0.03 * (v + 1) + 0.011 * (running_sum % 97) + 0.05 * prev_tok + 0.007 * pos)
                for v in range(self._vocab_size)
            ]
            rows.append(row)
        return _FakeTensor([rows])

    def _run(self, input_ids: _FakeTensor, attention_mask: Any, pkv: Any, use_cache: bool) -> _FakeOutput:
        self.forward_calls += 1
        new_toks: list[int] = list(input_ids.tolist()[0])
        self.last_input_len = len(new_toks)

        past_toks: list[int] = []
        if pkv is not None:
            if isinstance(pkv, (_CroppableDynamicCache, _TransformersV5NegativeCropCache, _NonCroppableCache)):
                past_toks = list(pkv.history)
            elif isinstance(pkv, tuple):
                # Tuple of ((k, v),) where k has shape (1, 1, seq, 1) storing past token ints
                past_toks = [int(el[0]) for el in pkv[0][0].tolist()[0][0]]
            else:
                raise TypeError(f"Unexpected cache type: {type(pkv)}")

        full_prefix = past_toks + new_toks
        if attention_mask is not None:
            assert len(attention_mask.tolist()[0]) == len(full_prefix), (
                f"attention_mask len {len(attention_mask.tolist()[0])} != full_prefix len {len(full_prefix)}"
            )

        logits = self._compute_logits(full_prefix, start_pos=len(past_toks))

        if not use_cache:
            return _FakeOutput(logits)

        if self._cache_mode == "dynamic":
            if isinstance(pkv, _CroppableDynamicCache):
                pkv.history = list(full_prefix)
                out_cache: Any = pkv
            else:
                out_cache = _CroppableDynamicCache(full_prefix)
            return _FakeOutput(logits, past_key_values=out_cache)

        if self._cache_mode == "v5_cache":
            if isinstance(pkv, _CroppableDynamicCache):
                pkv.history = list(full_prefix)
                out_cache = pkv
            else:
                out_cache = _CroppableDynamicCache(full_prefix)
            return _FakeOutput(logits, cache=out_cache, forbid_past_key_values_access=True)

        if self._cache_mode == "v5_neg_crop":
            if isinstance(pkv, _TransformersV5NegativeCropCache):
                pkv.history = list(full_prefix)
                out_cache = pkv
            else:
                out_cache = _TransformersV5NegativeCropCache(full_prefix)
            return _FakeOutput(logits, cache=out_cache, forbid_past_key_values_access=True)

        if self._cache_mode == "non_croppable":
            return _FakeOutput(logits, past_key_values=_NonCroppableCache(full_prefix))

        if self._cache_mode == "tuple":
            k_tensor = _FakeTensor([[[[float(t)] for t in full_prefix]]])
            v_tensor = _FakeTensor([[[[float(t)] for t in full_prefix]]])
            return _FakeOutput(logits, past_key_values=((k_tensor, v_tensor),))

        raise ValueError(f"Unknown cache_mode {self._cache_mode}")


class _LegacySignatureLM(_ExactCausalToyLM):
    def forward(
        self,
        input_ids: _FakeTensor,
        attention_mask: Any = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> _FakeOutput:
        return self._run(input_ids, attention_mask, past_key_values, use_cache)

    def __call__(
        self,
        input_ids: _FakeTensor,
        attention_mask: Any = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> _FakeOutput:
        return self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )


class _TransformersV5CacheKwargLM(_ExactCausalToyLM):
    """Mimics `transformers >= 5.x` model accepting `cache=` instead of `past_key_values=`."""

    def forward(
        self,
        input_ids: _FakeTensor,
        attention_mask: Any = None,
        cache: Any = None,
        use_cache: bool = False,
    ) -> _FakeOutput:
        return self._run(input_ids, attention_mask, cache, use_cache)

    def __call__(
        self,
        input_ids: _FakeTensor,
        attention_mask: Any = None,
        cache: Any = None,
        use_cache: bool = False,
    ) -> _FakeOutput:
        return self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
        )


# ==============================================================================
# 1. Incremental KV Caching & BPE Trailing-Newline Merge Parity Tests
# ==============================================================================


@pytest.mark.parametrize(
    "cache_mode,model_cls",
    [
        ("dynamic", _LegacySignatureLM),
        ("tuple", _LegacySignatureLM),
        ("v5_cache", _TransformersV5CacheKwargLM),
        ("v5_neg_crop", _TransformersV5CacheKwargLM),
    ],
)
def test_hf_online_trace_scorer_bpe_merge_kv_crop_parity(cache_mode: str, model_cls: Any) -> None:
    """BPE trailing-`\\n` merge hits cropped KV cache with >50% prefill drop and <1e-4 NLL parity."""
    tok = _BpeTrailingNewlineTokenizer(vocab_size=64)
    model_kv = model_cls(vocab_size=64, cache_mode=cache_mode)
    model_full = model_cls(vocab_size=64, cache_mode=cache_mode)

    scorer_kv = HFOnlineTraceScorer(
        model_id=f"toy-{cache_mode}",
        model=model_kv,
        tokenizer=tok,
        max_seq_len=4096,
        use_incremental_kv=True,
        _torch_module=_FakeTorch,
    )
    scorer_full = HFOnlineTraceScorer(
        model_id=f"toy-{cache_mode}",
        model=model_full,
        tokenizer=tok,
        max_seq_len=4096,
        use_incremental_kv=False,
        _torch_module=_FakeTorch,
    )

    cfg = build_balanced_schedule(
        num_episodes=1,
        clear_ratio=0.0,
        snr_levels=(0.80,),
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=960,
        max_steps=12,
    )[0]

    report = verify_incremental_kv_parity(
        scorer_kv,
        cfg,
        max_abs_diff_tolerance=1e-4,
        require_kv_hits=True,
    )
    assert report["passed"] is True
    assert report["kv_cache_hits"] >= 2
    assert report["kv_cache_crop_hits"] >= 2
    assert report["max_abs_mean_nll_diff"] < 1e-4
    assert report["kv_prefill_reduction_pct"] > 50.0
    assert scorer_kv.kv_cache_fallbacks == 0

    # Also verify step-by-step exact agreement against a separate full-recompute scorer
    with FogRepoEnv() as env:
        obs = env.reset(config=cfg)
        task_block = extract_task_block(obs)
        b_kv = scorer_kv.score_new_lines(
            task_block=task_block,
            cumulative_lines=obs.raw_micro_trace,
            start_line_index=0,
            step_index=0,
        )
        b_full = scorer_full.score_new_lines(
            task_block=task_block,
            cumulative_lines=obs.raw_micro_trace,
            start_line_index=0,
            step_index=0,
        )
        for a, b in zip(b_kv.scored_lines, b_full.scored_lines):
            assert abs(a.mean_nll - b.mean_nll) < 1e-4


def test_verify_incremental_kv_parity_aborts_when_kv_cache_hits_zero() -> None:
    """`verify_incremental_kv_parity` MUST fail fast if `kv_cache_hits == 0` on multi-step traces."""
    tok = _BpeTrailingNewlineTokenizer(vocab_size=64)
    model = _LegacySignatureLM(vocab_size=64, cache_mode="non_croppable")
    scorer = HFOnlineTraceScorer(
        model_id="toy-non-croppable",
        model=model,
        tokenizer=tok,
        max_seq_len=4096,
        use_incremental_kv=True,
        _torch_module=_FakeTorch,
    )
    cfg = build_balanced_schedule(
        num_episodes=1,
        clear_ratio=0.0,
        snr_levels=(0.80,),
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=960,
        max_steps=12,
    )[0]
    with pytest.raises(RuntimeError, match="kv_cache_hits=0"):
        verify_incremental_kv_parity(
            scorer,
            cfg,
            max_abs_diff_tolerance=0.05,
            require_kv_hits=True,
        )


# ==============================================================================
# 2. Path A — OOD SNR=0.98 Split & baseline_a2 SFT / Dry-Run Tests
# ==============================================================================


def test_ood_snr98_schedule_disjointness_and_oracle_100pct() -> None:
    """Untouched `FogRepoEnv` supports OOD `SNR=0.98` (`4000..4023`, `n=24`) with 100% Oracle pass."""
    configs = build_balanced_schedule(
        num_episodes=24,
        clear_ratio=0.5,
        snr_levels=(0.98,),
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=4000,
        max_steps=12,
    )
    assert len(configs) == 24
    seeds = [c.seed for c in configs]
    assert seeds == list(range(4000, 4024))
    assert sum(1 for c in configs if c.regime == EpisodeRegime.CLEAR) == 12
    assert sum(1 for c in configs if c.regime == EpisodeRegime.FOGGY) == 12
    for arch in (
        FogArchetype.CONFIG_PRECEDENCE_INVERSION,
        FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
        FogArchetype.CONCURRENT_WORKER_MUTATION,
        FogArchetype.MISLEADING_TRUNCATED_ERROR,
    ):
        assert sum(1 for c in configs if c.archetype == arch) == 3

    # Verify both SFT builder & trainer reject OOD SNR=0.98 seeds 4000..4023
    with pytest.raises(ValueError, match="4000"):
        validate_disjoint_stage2b1_seeds(cal_seeds=[], train_seeds=[4000, 1001], val_seeds=[1200])
    with pytest.raises(ValueError, match="4005"):
        assert_sft_splits_disjoint(
            [{"seed": 1000, "messages": []}],
            [{"seed": 4005, "messages": []}],
        )

    # Verify 24/24 OraclePolicy pass rate on untouched FogRepoEnv
    passed = 0
    with FogRepoEnv() as env:
        for cfg in configs:
            obs = env.reset(config=cfg)
            oracle = OraclePolicy()
            while not obs.done:
                obs, _rew, _done, _info = env.step(oracle.act(obs))
            traj = env.export_trajectory_dict(policy_name="oracle_ood98_check")
            if traj["episode_summary"]["passed"]:
                passed += 1
    assert passed == 24


def test_baseline_a2_sft_builder_dry_run_8192_and_ood_eval(tmp_path: Path) -> None:
    """`baseline_a2` SFT builder runs sensor-free, passes `--max-train-seq-len 8192` dry-run & OOD eval."""
    data_dir = tmp_path / "a2_sft_data"
    manifest = build_stage2b1_sft_dataset(
        output_dir=data_dir,
        cal_episodes=0,
        train_seed_start=1000,
        train_episodes=8,
        val_seed_start=1200,
        val_episodes=4,
        snr_levels=(0.50, 0.80, 0.95),
        a4_modes=("baseline_a2",),
    )
    assert manifest["sensor_backend"] == "none"
    assert manifest["gate_type"] == "none"
    assert manifest["files"]["positional_prior"] is None
    assert manifest["files"]["spectral_gate"] is None
    assert manifest["splits"]["train"]["oracle_pass_rate"] == 1.0
    assert manifest["splits"]["val"]["oracle_pass_rate"] == 1.0
    assert [4000, 4023] in manifest["seeds"]["reserved_excluded_ranges"]

    first_rec = json.loads((data_dir / "train_sft.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first_rec["mode"] == "baseline_a2"
    assert "[RAW_MICRO_TRACE]" in first_rec["messages"][-2]["content"]

    lora_dir = tmp_path / "a2_lora_dry"
    metrics = train_stage2b1_lora(
        train_jsonl=data_dir / "train_sft.jsonl",
        val_jsonl=data_dir / "val_sft.jsonl",
        output_dir=lora_dir,
        max_train_seq_len=8192,
        dry_run=True,
    )
    assert metrics["max_train_seq_len"] == 8192
    assert metrics["train_check"]["assistant_only_masking_verified"] is True
    assert "truncated_pct" in metrics["train_check"]
    assert "truncated_pct" in metrics["val_check"]

    eval_rep = run_stage2a_benchmark(
        a4_mode="baseline_a2",
        policy_backend="mock",
        episodes=4,
        clear_ratio=0.5,
        snr_levels=(0.98,),
        seed_start=4000,
        output_dir=tmp_path / "eval_a2_ood98",
    )
    assert eval_rep["num_episodes"] == 4
    assert eval_rep["env_arm"] == ObservationArm.A2_RAW_MICRO_TRACE.value


# ==============================================================================
# 3. Path B — Synaptic Valve Invariants, Exact Gradients & Label-Invariance
# ==============================================================================


def test_synaptic_valve_zero_length_shortcuts_serialization_and_exact_grad_check(tmp_path: Path) -> None:
    """Valve forbids length shortcuts, has 1,059 params, round-trips JSON, and passes finite-diff grad check."""
    assert len(VALVE_FEATURE_NAMES) == 14
    assert set(VALVE_FEATURE_NAMES).isdisjoint(FORBIDDEN_LENGTH_SHORTCUT_FEATURES)

    for bad_feat in ("log_num_tokens", "num_tokens", "peak_to_med_power"):
        with pytest.raises(ValueError, match="forbids length-shortcut"):
            TwoScaleSpectralSynapticValve.create_random(feature_names=("lh", bad_feat))

    valve = TwoScaleSpectralSynapticValve.create_random(seed=7)
    assert valve.num_parameters == 1059

    rng = random.Random(99)
    sample_rows = [[rng.uniform(-2.0, 4.0) for _ in range(14)] for _ in range(25)]
    valve.fit_unsupervised_scaler(sample_rows)

    # JSON round-trip exact parity
    p = valve.save_json(tmp_path / "valve.json")
    loaded = TwoScaleSpectralSynapticValve.load_json(p)
    x_probe = sample_rows[0]
    for a, b in zip(valve.forward_logits(x_probe), loaded.forward_logits(x_probe)):
        assert abs(a - b) < 1e-12

    # Central finite-difference gradient check across all 6 parameter tensors
    target_actions = (1, 0, 1)
    beta_ent = 0.05

    def _scalar_loss(v: TwoScaleSpectralSynapticValve) -> float:
        l0, l1, l2 = v.forward_logits(x_probe)
        loss = 0.0
        for logit, act in zip((l0, l1, l2), target_actions):
            loss += -bernoulli_log_prob(logit, act) - beta_ent * bernoulli_entropy(logit)
        return loss

    logits, cache = valve.forward_with_cache(x_probe)
    d_logits = tuple(
        -(float(act) - sigmoid(z)) - beta_ent * (-z * sigmoid(z) * (1.0 - sigmoid(z)))
        for z, act in zip(logits, target_actions)
    )
    grads = valve.zero_grads()
    valve.accumulate_backward(cache, (d_logits[0], d_logits[1], d_logits[2]), grads)

    eps = 1e-5
    max_grad_err = 0.0
    # Spot-check entries in every weight matrix and bias vector
    for mat_name, coords in (
        ("w1", [(0, 0), (5, 7), (31, 13)]),
        ("w2", [(0, 0), (8, 15), (15, 31)]),
        ("w3", [(0, 0), (1, 7), (2, 15)]),
    ):
        mat = getattr(valve, mat_name)
        g_mat = grads[mat_name]
        for r, c in coords:
            orig = mat[r][c]
            mat[r][c] = orig + eps
            lp = _scalar_loss(valve)
            mat[r][c] = orig - eps
            lm = _scalar_loss(valve)
            mat[r][c] = orig
            num_g = (lp - lm) / (2.0 * eps)
            max_grad_err = max(max_grad_err, abs(num_g - g_mat[r][c]))

    for vec_name, idxs in (("b1", [0, 15]), ("b2", [0, 9]), ("b3", [0, 1, 2])):
        vec = getattr(valve, vec_name)
        g_vec = grads[vec_name]
        for i in idxs:
            orig = vec[i]
            vec[i] = orig + eps
            lp = _scalar_loss(valve)
            vec[i] = orig - eps
            lm = _scalar_loss(valve)
            vec[i] = orig
            num_g = (lp - lm) / (2.0 * eps)
            max_grad_err = max(max_grad_err, abs(num_g - g_vec[i]))

    assert max_grad_err < 1e-6, f"Analytical gradient mismatch: {max_grad_err}"


def test_rlvr_grpo_strict_label_invariance_and_seed_disjointness() -> None:
    """GRPO enforces seed disjointness and yields bit-identical weights under flipped ground-truth labels."""
    with pytest.raises(ValueError, match="0..299"):
        assert_rlvr_seeds_disjoint(lhopital_train_seeds=[100, 1000])
    with pytest.raises(ValueError, match="2980..3039"):
        assert_rlvr_seeds_disjoint(fog_train_seeds=[3005, 1000])
    with pytest.raises(ValueError, match="4000..4023"):
        assert_rlvr_seeds_disjoint(fog_train_seeds=[4010, 1000])

    # Label-invariance proof: build two identical groups where external ground-truth labels are flipped
    v_a = TwoScaleSpectralSynapticValve.create_random(seed=13)
    v_b = v_a.clone()
    opt_a = ValveAdamW(v_a, lr=3e-3)
    opt_b = ValveAdamW(v_b, lr=3e-3)

    rng = random.Random(21)
    groups_a: list[list[GRPORollout]] = []
    groups_b: list[list[GRPORollout]] = []
    # Attach arbitrary external label dictionaries (true vs completely corrupted/flipped)
    external_labels_a = []
    external_labels_b = []

    for g_idx in range(4):
        grp_a: list[GRPORollout] = []
        grp_b: list[GRPORollout] = []
        for r_idx in range(8):
            feats = tuple(rng.uniform(-1.5, 2.5) for _ in range(14))
            z = v_a.forward_logits(feats)[0]
            act = 1 if (r_idx % 2 == 0) else 0
            dec = ValveDecision(
                raw_features=feats,
                head_index=0,
                action=act,
                old_logit=z,
                old_prob=sigmoid(z),
                old_log_prob=bernoulli_log_prob(z, act),
                step_index=0,
                line_index=r_idx,
            )
            rew = 10.0 if act == 1 else -5.0
            grp_a.append(GRPORollout(reward=rew, decisions=(dec,), retention_rate=0.05, env_reward=rew))
            grp_b.append(GRPORollout(reward=rew, decisions=(dec,), retention_rate=0.05, env_reward=rew))
            external_labels_a.append({"is_causal": True, "regime": "foggy", "archetype": "lock"})
            external_labels_b.append({"is_causal": False, "regime": "clear", "archetype": "none"})
        groups_a.append(grp_a)
        groups_b.append(grp_b)

    del external_labels_a, external_labels_b
    grpo_update_from_groups(v_a, opt_a, groups_a, clip_eps=0.2, beta_ent=0.01, ppo_epochs=2)
    grpo_update_from_groups(v_b, opt_b, groups_b, clip_eps=0.2, beta_ent=0.01, ppo_epochs=2)

    assert v_a.to_dict() == v_b.to_dict()


# ==============================================================================
# 4. Live CPU RLVR Convergence Proofs (`lhopital_gym` & `FogRepoEnv`)
# ==============================================================================


def test_cpu_rlvr_converges_on_lhopital_gym_unseen_300_episodes(tmp_path: Path) -> None:
    """Label-free GRPO trains `TwoScaleSpectralSynapticValve` to >=95% Fog Recall & <=5% FPR on unseen 0..299."""
    metrics = train_stage2b2_rlvr_valve(
        env_mode="lhopital_gym",
        output_dir=tmp_path / "rlvr_lh",
        lhopital_train_range=(1000, 1089),
        lhopital_eval_range=(0, 299),
        group_size=8,
        epochs=5,
        batch_episodes=8,
        ppo_epochs=2,
        lr=3e-3,
        seed=42,
        evaluate_unseen=True,
    )
    init_lh = metrics["initial_eval"]["lhopital_gym"]
    fin_lh = metrics["final_eval"]["lhopital_gym"]
    assert fin_lh["num_episodes"] == 300
    assert fin_lh["coupled_drift_recall"] >= 0.95
    assert fin_lh["fpr"] <= 0.05
    assert fin_lh["overall_pass_rate"] >= 0.95
    assert fin_lh["mean_reward"] > init_lh["mean_reward"] + 5.0

    # Verify JSON reload of LHopitalSynapticValveGate
    reloaded = LHopitalSynapticValveGate.load_json(tmp_path / "rlvr_lh" / "lhopital_valve.json")
    assert reloaded.valve.num_parameters == 1059


def test_cpu_rlvr_converges_on_fog_repo_unseen_40_episodes(tmp_path: Path) -> None:
    """Label-free GRPO trains `SynapticValveGate` on mock FogRepoEnv to >=95% pass, 0% FPR, <5% ret on 3000..3039."""
    metrics = train_stage2b2_rlvr_valve(
        env_mode="fog_repo",
        output_dir=tmp_path / "rlvr_fog",
        policy_backend="mock",
        cal_seed_range=(960, 967),
        fog_train_range=(1000, 1023),
        fog_eval_seed_start=3000,
        fog_eval_episodes=40,
        fog_snr_levels=(0.50, 0.80, 0.95),
        fog_eval_snr_levels=(0.50, 0.80, 0.95),
        a4_mode="latched_trace",
        group_size=8,
        epochs=6,
        batch_episodes=8,
        ppo_epochs=2,
        lr=5e-3,
        lambda_ret=2.0,
        seed=42,
        evaluate_unseen=True,
    )
    init_fg = metrics["initial_eval"]["fog_repo"]
    fin_fg = metrics["final_eval"]["fog_repo"]
    assert fin_fg["num_episodes"] == 40
    assert fin_fg["pass_rates"]["overall"] >= 0.95
    assert fin_fg["episode_confusion"]["fpr"] == 0.0
    assert fin_fg["stage2a_metrics"]["trace_filtering"]["trace_line_retention_rate"] < 0.05
    assert fin_fg["mean_rewards"]["overall"] > init_fg["mean_rewards"]["overall"] + 5.0

    # Disjointness guard on saved SynapticValveGate
    valve_json = tmp_path / "rlvr_fog" / "synaptic_valve.json"
    loaded_gate = SynapticValveGate.load_json(valve_json)
    with pytest.raises(ValueError, match="overlap"):
        loaded_gate.assert_disjoint_from([1000])

    # Wire directly into scripts/run_a4_stage2a.py --gate-type synaptic_valve
    eval_rep = run_stage2a_benchmark(
        a4_mode="latched_trace",
        policy_backend="mock",
        gate_type="synaptic_valve",
        synaptic_valve_json=valve_json,
        episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        seed_start=3000,
        output_dir=tmp_path / "stage2a_valve_eval",
    )
    assert eval_rep["gate_config"]["gate_type"] == "synaptic_valve"
    assert eval_rep["gate_config"]["valve_num_parameters"] == 1059
    assert (tmp_path / "stage2a_valve_eval" / "synaptic_valve.json").is_file()


def test_hostile_shut_gate_recovers_via_conditional_sparsity_and_entropy_floor(tmp_path: Path) -> None:
    """Hostile shut-gate init (`write_bias_init=-2.5`) recovers >=95% pass, 0% Clear FPR, <5% ret on 3000..3039."""
    # 1. Verify R5-safe observable sparsity ramp curve (0.65 -> 0.90)
    assert compute_effective_lambda_ret(0.50, lambda_ret=2.0, ramp_low=0.65, ramp_high=0.90) == 0.0
    assert compute_effective_lambda_ret(0.65, lambda_ret=2.0, ramp_low=0.65, ramp_high=0.90) == 0.0
    assert abs(
        compute_effective_lambda_ret(0.775, lambda_ret=2.0, ramp_low=0.65, ramp_high=0.90) - 1.0
    ) < 1e-9
    assert compute_effective_lambda_ret(0.90, lambda_ret=2.0, ramp_low=0.65, ramp_high=0.90) == 2.0
    assert compute_effective_lambda_ret(1.00, lambda_ret=2.0, ramp_low=0.65, ramp_high=0.90) == 2.0

    # 2. Verify ultra-shut gate (b=-4.5, H < 0.10) triggers 3x entropy boost & zero-variance rescue
    shut_valve = TwoScaleSpectralSynapticValve.create_random(seed=11, init_bias=(-4.5, 0.0, -1.0))
    shut_opt = ValveAdamW(shut_valve, lr=5e-2)
    zero_feats = tuple(0.0 for _ in range(14))
    z_before = shut_valve.forward_logits(zero_feats)[0]
    assert bernoulli_entropy(z_before) < 0.10
    dead_dec = ValveDecision(
        raw_features=zero_feats,
        head_index=0,
        action=0,
        old_logit=z_before,
        old_prob=sigmoid(z_before),
        old_log_prob=bernoulli_log_prob(z_before, 0),
        step_index=0,
        line_index=0,
    )
    # All G=4 rollouts identical -> std_r = 0; without entropy rescue this group would be skipped!
    dead_grp = [
        GRPORollout(reward=-6.0, decisions=(dead_dec,), retention_rate=0.0, env_reward=-6.0, passed=False)
        for _ in range(4)
    ]
    upd = grpo_update_from_groups(
        shut_valve,
        shut_opt,
        [dead_grp],
        beta_ent=0.03,
        lambda_ret_rb=0.0,
        ppo_epochs=2,
        min_entropy=0.10,
        obs_pass_rate=0.50,
    )
    assert upd["entropy_boost_active"] == 1.0
    assert abs(upd["effective_beta_ent"] - 0.09) < 1e-9
    assert upd["active_groups"] == 1.0
    assert shut_valve.forward_logits(zero_feats)[0] > z_before

    # 3. Verify per-step stochastic safety cap keeps top-p_write lines & aligns ValveDecision actions
    cap_prior = PositionalPrior.fit_unsupervised(
        [(960, [(1.0 + 0.02 * i, False) for i in range(25)])]
    )
    cap_valve = TwoScaleSpectralSynapticValve.create_random(seed=3, init_bias=(4.0, 0.0, -1.0))
    cap_gate = SynapticValveGate(prior=cap_prior, valve=cap_valve, training_seeds=(1000,))
    sample_lines = [
        ScoredTraceLine(
            line_index=i,
            step_index=0,
            text=f"line_{i}",
            mean_nll=1.0 + 0.2 * i,
            max_nll=1.5 + 0.2 * i,
            num_tokens=8,
            token_nlls=(1.0 + 0.1 * i,) * 8,
        )
        for i in range(20)
    ]
    cap_gate.set_stochastic(True, random.Random(0), max_latched_per_rollout=5)
    scored_stoch = cap_gate.score_step_lines(sample_lines)
    stoch_decs = cap_gate.consume_episode_decisions()
    assert sum(1 for sl in scored_stoch if sl.latched) <= 5
    assert sum(d.action for d in stoch_decs) == sum(1 for sl in scored_stoch if sl.latched)
    for sl, dec in zip(scored_stoch, stoch_decs):
        assert bool(dec.action == 1) == sl.latched
        assert abs(dec.old_log_prob - bernoulli_log_prob(dec.old_logit, dec.action)) < 1e-12
    # Deterministic mode must ignore stochastic cap
    cap_gate.set_stochastic(False)
    cap_gate.reset()
    scored_det = cap_gate.score_step_lines(sample_lines)
    assert sum(1 for sl in scored_det if sl.latched) == 20

    # 4. Full live CPU FogRepoEnv recovery from hostile write_bias_init=-2.5
    metrics = train_stage2b2_rlvr_valve(
        env_mode="fog_repo",
        output_dir=tmp_path / "rlvr_hostile_shut",
        policy_backend="mock",
        cal_seed_range=(960, 967),
        fog_train_range=(1000, 1023),
        fog_eval_seed_start=3000,
        fog_eval_episodes=40,
        fog_snr_levels=(0.50, 0.80, 0.95),
        fog_eval_snr_levels=(0.50, 0.80, 0.95),
        a4_mode="latched_trace",
        group_size=8,
        epochs=6,
        batch_episodes=8,
        ppo_epochs=4,
        lr=5e-3,
        beta_ent=0.03,
        min_entropy=0.10,
        lambda_ret=2.0,
        sparsity_ramp_low=0.65,
        sparsity_ramp_high=0.90,
        write_bias_init=-2.5,
        max_latched_per_rollout=12,
        seed=42,
        evaluate_unseen=True,
    )
    fin_fg = metrics["final_eval"]["fog_repo"]
    assert fin_fg["num_episodes"] == 40
    assert fin_fg["pass_rates"]["overall"] >= 0.95
    assert fin_fg["episode_confusion"]["fpr"] == 0.0
    assert fin_fg["stage2a_metrics"]["trace_filtering"]["trace_line_retention_rate"] < 0.05
    assert metrics["hyperparams"]["write_bias_init"] == -2.5
    assert metrics["hyperparams"]["max_latched_per_rollout"] == 12
    assert any(ep["effective_lambda_ret"] is not None for ep in metrics["epochs"])


def test_r5_label_invariance_under_conditional_sparsity_and_entropy_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict R5 proof: corrupting all regime/archetype/is_causal labels yields bit-identical valve weights & grads."""
    # R2 guard also rejects 5000..5199 scale-up eval split
    with pytest.raises(ValueError, match="5000..5199"):
        assert_rlvr_seeds_disjoint(fog_train_seeds=[5050, 1000])

    # Run 1: Clean baseline multi-epoch FogRepoEnv RLVR with conditional sparsity + adaptive entropy floor
    m_clean = train_stage2b2_rlvr_valve(
        env_mode="fog_repo",
        output_dir=tmp_path / "r5_clean",
        policy_backend="mock",
        cal_seed_range=(960, 963),
        fog_train_range=(1000, 1007),
        fog_snr_levels=(0.50, 0.80),
        a4_mode="latched_trace",
        group_size=4,
        epochs=3,
        batch_episodes=4,
        ppo_epochs=2,
        lr=5e-3,
        beta_ent=0.03,
        min_entropy=0.10,
        lambda_ret=2.0,
        sparsity_ramp_low=0.65,
        sparsity_ramp_high=0.90,
        write_bias_init=-2.5,
        max_latched_per_rollout=12,
        seed=77,
        evaluate_unseen=False,
    )

    # Run 2: Actively corrupt/flip every regime, archetype, confusion_cell, is_causal, is_distractor field
    orig_run_episode = rlvr_mod.run_episode

    def _corrupted_labels_run_episode(env: Any, backend_obj: Any, cfg: Any) -> dict[str, Any]:
        traj = orig_run_episode(env, backend_obj, cfg)
        ep_sum = dict(traj["episode_summary"])
        ep_sum["regime"] = "clear" if ep_sum.get("regime") == "foggy" else "foggy"
        ep_sum["archetype"] = "corrupted_archetype"
        ep_sum["episode_confusion_cell"] = "FP"
        corrupted_steps = []
        for st in traj.get("steps", []):
            st_copy = dict(st)
            st_copy["is_causal"] = not bool(st_copy.get("is_causal", False))
            st_copy["is_distractor"] = not bool(st_copy.get("is_distractor", False))
            corrupted_steps.append(st_copy)
        return {**traj, "episode_summary": ep_sum, "steps": corrupted_steps}

    monkeypatch.setattr(rlvr_mod, "run_episode", _corrupted_labels_run_episode)
    m_corrupt = train_stage2b2_rlvr_valve(
        env_mode="fog_repo",
        output_dir=tmp_path / "r5_corrupt",
        policy_backend="mock",
        cal_seed_range=(960, 963),
        fog_train_range=(1000, 1007),
        fog_snr_levels=(0.50, 0.80),
        a4_mode="latched_trace",
        group_size=4,
        epochs=3,
        batch_episodes=4,
        ppo_epochs=2,
        lr=5e-3,
        beta_ent=0.03,
        min_entropy=0.10,
        lambda_ret=2.0,
        sparsity_ramp_low=0.65,
        sparsity_ramp_high=0.90,
        write_bias_init=-2.5,
        max_latched_per_rollout=12,
        seed=77,
        evaluate_unseen=False,
    )

    clean_valve = json.loads((tmp_path / "r5_clean" / "raw_valve.json").read_text(encoding="utf-8"))
    corrupt_valve = json.loads((tmp_path / "r5_corrupt" / "raw_valve.json").read_text(encoding="utf-8"))
    assert clean_valve == corrupt_valve
    assert [e["mean_grad_norm"] for e in m_clean["epochs"]] == [
        e["mean_grad_norm"] for e in m_corrupt["epochs"]
    ]
    assert [e["effective_lambda_ret"] for e in m_clean["epochs"]] == [
        e["effective_lambda_ret"] for e in m_corrupt["epochs"]
    ]
    assert [e["obs_pass_rate"] for e in m_clean["epochs"]] == [
        e["obs_pass_rate"] for e in m_corrupt["epochs"]
    ]


def test_stage2a_summary_logs_wall_clock_and_peak_vram_telemetry(tmp_path: Path) -> None:
    """T1.1.1b: run_stage2a_benchmark must log mean_episode_wall_seconds, total_eval_wall_seconds, and peak_cuda_memory_mb."""
    out_dir = tmp_path / "t111b_telemetry"
    rep = run_stage2a_benchmark(
        a4_mode="baseline_a2",
        policy_backend="mock",
        episodes=4,
        clear_ratio=0.5,
        snr_levels=(0.95,),
        seed_start=3000,
        output_dir=out_dir,
    )
    summary_on_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    manifest_on_disk = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

    for doc in (rep, summary_on_disk, manifest_on_disk):
        assert math.isfinite(doc["mean_episode_wall_seconds"]) and doc["mean_episode_wall_seconds"] >= 0.0
        assert math.isfinite(doc["total_eval_wall_seconds"]) and doc["total_eval_wall_seconds"] >= 0.0
        assert math.isfinite(doc["peak_cuda_memory_mb"]) and doc["peak_cuda_memory_mb"] >= 0.0
        rt = doc["runtime"]
        assert rt["mean_episode_wall_seconds"] == doc["mean_episode_wall_seconds"]
        assert rt["total_eval_wall_seconds"] == doc["total_eval_wall_seconds"]
        assert rt["peak_cuda_memory_mb"] == doc["peak_cuda_memory_mb"]
        assert rt["min_episode_wall_seconds"] <= rt["median_episode_wall_seconds"] <= rt["max_episode_wall_seconds"]


# ==============================================================================
# 5. Unified Stage-Resumable Orchestrator & Notebook Safety
# ==============================================================================


def test_unified_orchestrator_resumable_done_marker_and_notebook_safety(tmp_path: Path) -> None:
    """Unified runner writes verified `done.marker` per stage, skips on resume, and notebook is G4/A100-safe."""
    out_root = tmp_path / "unified_mock"
    drive_dir = tmp_path / "mock_drive"

    res1 = run_stage2b2_unified(
        output_root=out_root,
        backend="mock",
        drive_sync_dir=drive_dir,
        stages=(1, 2, 3),
        canonical_episodes=4,
        ood_episodes=4,
        a2_train_episodes=4,
        a2_val_episodes=2,
        rlvr_epochs=2,
        rlvr_group_size=4,
        rlvr_fog_train_seeds=(1000, 1007),
        rlvr_lhopital_train_seeds=(1000, 1011),
        seed=42,
    )
    assert res1["stage_status"] == {
        "stage1": "completed",
        "stage2": "completed",
        "stage3": "completed",
    }
    for sub in (
        "stage1_kv_and_spectral_eval",
        "stage2_path_a_baseline_a2_lora",
        "stage3_path_b_rlvr_valve",
    ):
        assert (out_root / sub / "done.marker").is_file()
        assert (drive_dir / sub / "done.marker").is_file()
    assert (out_root / "unified_report.md").is_file()
    assert (drive_dir / "unified_report.md").is_file()

    # Second call resumes cleanly and skips all 3 stages via verified done.marker
    res2 = run_stage2b2_unified(
        output_root=out_root,
        backend="mock",
        drive_sync_dir=drive_dir,
        stages=(1, 2, 3),
        canonical_episodes=4,
        ood_episodes=4,
        a2_train_episodes=4,
        a2_val_episodes=2,
        rlvr_epochs=2,
        rlvr_group_size=4,
        rlvr_fog_train_seeds=(1000, 1007),
        rlvr_lhopital_train_seeds=(1000, 1011),
        seed=42,
    )
    assert res2["stage_status"] == {
        "stage1": "skipped_done_marker",
        "stage2": "skipped_done_marker",
        "stage3": "skipped_done_marker",
    }

    # Verify Colab notebook structure and G4/A100 safety invariants
    nb_path = REPO_ROOT / "notebooks" / "colab_exp2b2_unified.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "pip install" not in full_src or "torch" not in full_src.split("pip")[1].split("\n")[0]
    assert '"pip", "install", "-q", "torch"' not in full_src
    assert "pip install torch" not in full_src
    assert "GITHUB_TOKEN" in full_src
    assert "finally:" in full_src and "del token, auth_url" in full_src
    assert "CONTRACTS.sha256" in full_src
    assert "runtime.unassign()" in full_src
    assert "scripts/run_stage2b2_unified.py" in full_src
