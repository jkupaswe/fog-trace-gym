"""Stage 2B-1 unit tests: two-scale spectral sensor, KV-cached HF scorer, and disjoint Oracle SFT.

Runs 100% on pure local CPU (no torch/transformers/peft/numpy required):
1. Intra-line spectral feature length-invariance & strict exclusion of length shortcuts
   (`log_num_tokens`, `peak_to_med_power`), plus real Exp 1 parity check if artifact present.
2. Cross-step AC `rfft` spectrum verification on `lhopital_gym` (100% Recall / 0% FPR).
3. `SpectralLineGate` disjoint-seed enforcement & JSON round-trip.
4. BPE-safe incremental KV-cache exactness, O(N) prefill reduction, BPE-merge & max_seq_len
   fallbacks, and PEFT `disable_adapter()` protection directly inside `HFOnlineTraceScorer`.
5. End-to-end disjoint `build_stage2b1_sft_data.py` mock smoke, assistant-only `-100`
   label masking via `train_stage2b1_sft.py`, `run_a4_stage2a.py --gate-type spectral`
   integration, and Colab notebook safety checks.
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import json
import math
from pathlib import Path
import random
import re
from types import SimpleNamespace
from typing import Any

import pytest

from a4_memory.sensor import (
    HFOnlineTraceScorer,
    PositionalPrior,
    POSITIONAL_BUCKETS,
)
from a4_memory.spectral import (
    DEFAULT_SPECTRAL_FEATURES,
    FORBIDDEN_LENGTH_SHORTCUT_FEATURES,
    SpectralLineGate,
    compute_cross_step_ac_spectrum,
    extract_intra_line_spectral_features,
)
from lhopital_gym.env import (
    LHopitalAction,
    LHopitalConfig,
    LHopitalRegime,
    LHopitalStreamEnv,
)
from fog_gym.contracts import EpisodeConfig, EpisodeRegime, FogArchetype, ObservationArm
from lhopital_gym.gates import parse_drain_points
from scripts.build_stage2b1_sft_data import (
    ALL_RESERVED_SEEDS,
    build_stage2b1_sft_dataset,
    validate_disjoint_stage2b1_seeds,
    verify_incremental_kv_parity,
)
from scripts.run_a4_stage2a import run_stage2a_benchmark
from scripts.train_stage2b1_sft import (
    _SimpleDryRunTokenizer,
    assert_sft_splits_disjoint,
    build_masked_sft_example,
    cosine_warmup_lr_multiplier,
    train_stage2b1_lora,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Pure-Python Tiny Tensor + Autoregressive Causal LM Shim for HFOnlineTraceScorer
# ---------------------------------------------------------------------------


class _TinyTensor:
    """Minimal nested-list tensor shim implementing the exact surface `HFOnlineTraceScorer` calls."""

    clone_calls: int = 0

    def __init__(self, data: Any, *, dtype: str = "float32", device: str = "cpu") -> None:
        self._data = data
        self.dtype = dtype
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        dims: list[int] = []
        cur = self._data
        while isinstance(cur, list):
            dims.append(len(cur))
            if not cur:
                break
            cur = cur[0]
        return tuple(dims)

    def to(self, device: str) -> _TinyTensor:
        return _TinyTensor(self._data, dtype=self.dtype, device=device)

    def float(self) -> _TinyTensor:
        return _TinyTensor(self._data, dtype="float32", device=self.device)

    def detach(self) -> _TinyTensor:
        return self

    def clone(self) -> _TinyTensor:
        _TinyTensor.clone_calls += 1

        def _deep(val: Any) -> Any:
            return [_deep(x) for x in val] if isinstance(val, list) else val

        return _TinyTensor(_deep(self._data), dtype=self.dtype, device=self.device)

    def cpu(self) -> _TinyTensor:
        return self

    def tolist(self) -> Any:
        return self._data

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple):
            return self._slice_multi(self._data, key)
        if isinstance(key, slice):
            return _TinyTensor(self._data[key], dtype=self.dtype, device=self.device)
        val = self._data[key]
        return _TinyTensor(val, dtype=self.dtype, device=self.device) if isinstance(val, list) else val

    def _slice_multi(self, data: Any, keys: tuple[Any, ...]) -> Any:
        k0 = keys[0]
        rest = keys[1:]
        if isinstance(k0, slice):
            sliced = data[k0]
            if not rest:
                return _TinyTensor(sliced, dtype=self.dtype, device=self.device)
            return _TinyTensor(
                [self._slice_multi(item, rest)._data for item in sliced],
                dtype=self.dtype,
                device=self.device,
            )
        sub = data[k0]
        if not rest:
            return _TinyTensor(sub, dtype=self.dtype, device=self.device) if isinstance(sub, list) else sub
        return self._slice_multi(sub, rest)


class _TinyF:
    @staticmethod
    def cross_entropy(logits_2d: _TinyTensor, targets_1d: _TinyTensor, reduction: str = "none") -> _TinyTensor:
        assert reduction == "none"
        rows = logits_2d.tolist()
        tgts = targets_1d.tolist()
        out: list[float] = []
        for row, tgt in zip(rows, tgts):
            m = max(row)
            lse = m + math.log(sum(math.exp(v - m) for v in row))
            out.append(float(lse - row[int(tgt)]))
        return _TinyTensor(out)


class _TinyTorch:
    long = "int64"
    float32 = "float32"
    bfloat16 = "bfloat16"
    nn = SimpleNamespace(functional=_TinyF)
    cuda = SimpleNamespace(is_available=staticmethod(lambda: False), empty_cache=staticmethod(lambda: None))

    @staticmethod
    def inference_mode() -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    @staticmethod
    def tensor(data: Any, *, dtype: str = "float32", device: str = "cpu") -> _TinyTensor:
        return _TinyTensor(data, dtype=dtype, device=device)

    @staticmethod
    def ones(shape: tuple[int, ...], *, dtype: str = "int64", device: str = "cpu") -> _TinyTensor:
        def _build(dims: tuple[int, ...]) -> Any:
            if len(dims) == 1:
                return [1] * dims[0]
            return [_build(dims[1:]) for _ in range(dims[0])]

        return _TinyTensor(_build(shape), dtype=dtype, device=device)

    @staticmethod
    def cat(tensors: Sequence[_TinyTensor], dim: int = 0) -> _TinyTensor:
        assert dim == 0
        merged: list[Any] = []
        for t in tensors:
            merged.extend(t.tolist())
        return _TinyTensor(merged)


class _TinyOffsetTokenizer:
    """Fast offset-tracking tokenizer with optional simulated BPE boundary merge."""

    def __init__(self, *, merge_trigger_substring: str | None = None) -> None:
        self._vocab: dict[str, int] = {"<bos>": 1}
        self._merge_trigger = merge_trigger_substring
        self._pat = re.compile(r"\S+")

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = 2 + (len(self._vocab) % 30)
        return self._vocab[tok]

    def __call__(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = True,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 8192,
        add_special_tokens: bool = True,
    ) -> dict[str, _TinyTensor]:
        del return_offsets_mapping, return_tensors, truncation
        ids: list[int] = [1] if add_special_tokens else []
        offsets: list[list[int]] = [[0, 0]] if add_special_tokens else []

        matches = list(self._pat.finditer(text))
        # Optional simulated BPE merge altering token IDs near the end of step 1 when trigger arrives
        if self._merge_trigger and self._merge_trigger in text and len(matches) >= 3:
            merged_first = True
        else:
            merged_first = False

        for idx, m in enumerate(matches):
            tok_str = m.group(0)
            if merged_first and idx == 2:
                tok_str = tok_str + "_BPE_MERGED"
            ids.append(self._id(tok_str))
            offsets.append([m.start(), m.end()])

        ids = ids[:max_length]
        offsets = offsets[:max_length]
        return {
            "input_ids": _TinyTensor([ids], dtype="int64"),
            "attention_mask": _TinyTensor([[1] * len(ids)], dtype="int64"),
            "offset_mapping": _TinyTensor([offsets], dtype="int64"),
        }


class _TinyDynamicCache:
    """Simulates `transformers >= 4.45` mutable `DynamicCache` with `.get_seq_length()`."""

    def __init__(self, hidden: list[float], seq_len: int) -> None:
        self.hidden = list(hidden)
        self.seq_len = int(seq_len)

    def get_seq_length(self) -> int:
        return self.seq_len


class _TinyAutoregressivePEFTModel:
    """Deterministic causal recurrent LM with `DynamicCache` + PEFT `disable_adapter()` toggle."""

    def __init__(
        self,
        vocab_size: int = 36,
        hidden_dim: int = 6,
        *,
        corrupt_kv_delta: float = 0.0,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self._corrupt_kv_delta = float(corrupt_kv_delta)
        rng = random.Random(1337)
        self._embed = [[rng.uniform(-0.8, 0.8) for _ in range(hidden_dim)] for _ in range(vocab_size)]
        self._w_base = [[rng.uniform(-0.7, 0.7) for _ in range(hidden_dim)] for _ in range(vocab_size)]
        # Strongly distinct LoRA perturbation so missing `disable_adapter()` causes huge NLL drift
        self._w_lora = [[rng.uniform(2.5, 4.5) for _ in range(hidden_dim)] for _ in range(vocab_size)]
        self._adapter_enabled: bool = True
        self.base_forward_calls: int = 0
        self.adapter_active_forward_calls: int = 0
        self.observed_attention_mask_lens: list[int] = []

    def eval(self) -> _TinyAutoregressivePEFTModel:
        return self

    def parameters(self):
        return iter([SimpleNamespace(device="cpu")])

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = self._adapter_enabled
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = prev

    def __call__(
        self,
        *,
        input_ids: _TinyTensor,
        attention_mask: _TinyTensor | None = None,
        past_key_values: _TinyDynamicCache | None = None,
        use_cache: bool = False,
    ) -> Any:
        if self._adapter_enabled:
            self.adapter_active_forward_calls += 1
        else:
            self.base_forward_calls += 1

        seq = input_ids.tolist()[0]
        if past_key_values is not None:
            h, past_len = list(past_key_values.hidden), past_key_values.get_seq_length()
        else:
            h, past_len = [0.0] * self.hidden_dim, 0

        if attention_mask is not None:
            mask_len = int(attention_mask.shape[1])
            self.observed_attention_mask_lens.append(mask_len)
            # Enforce transformers >= 4.45 DynamicCache invariant: mask spans past + new tokens
            assert mask_len == past_len + len(seq), (
                f"attention_mask length {mask_len} != cached_len({past_len}) + new_len({len(seq)})"
            )

        logits_seq: list[list[float]] = []
        for pos_offset, tid in enumerate(seq):
            t_idx = int(tid) % self.vocab_size
            pos = past_len + pos_offset + 1
            emb = self._embed[t_idx]
            # Strictly causal state transition (depends ONLY on prefix up to current token)
            h = [0.65 * h[j] + 0.35 * emb[j] + 0.01 * math.sin(pos * (j + 1)) for j in range(self.hidden_dim)]
            row: list[float] = []
            for v in range(self.vocab_size):
                base_val = sum(self._w_base[v][j] * h[j] for j in range(self.hidden_dim))
                if self._adapter_enabled:
                    base_val += sum(self._w_lora[v][j] * h[j] for j in range(self.hidden_dim))
                if past_key_values is not None and self._corrupt_kv_delta != 0.0:
                    base_val += self._corrupt_kv_delta * (1.0 if v == 0 else -1.0)
                row.append(base_val)
            logits_seq.append(row)

        if use_cache:
            if past_key_values is not None:
                # Mutate in-place like HuggingFace DynamicCache
                past_key_values.hidden = list(h)
                past_key_values.seq_len = past_len + len(seq)
                next_pkv = past_key_values
            else:
                next_pkv = _TinyDynamicCache(h, past_len + len(seq))
        else:
            next_pkv = None

        return SimpleNamespace(
            logits=_TinyTensor([logits_seq]),
            past_key_values=next_pkv,
        )


def _make_dummy_prior(cal_seeds: Sequence[int] = (900, 901, 902)) -> PositionalPrior:
    return PositionalPrior(
        mu_pos={b: 1.2 for b in POSITIONAL_BUCKETS},
        mad_pos={b: 0.15 for b in POSITIONAL_BUCKETS},
        bucket_counts={b: 10 for b in POSITIONAL_BUCKETS},
        calibration_seeds=tuple(cal_seeds),
        model="test-model",
        protocol="unit_test",
    )


# ---------------------------------------------------------------------------
# 1. Scale 1: Intra-Line Spectral Features & Zero Length Shortcuts
# ---------------------------------------------------------------------------


def test_intra_line_spectral_features_exclude_length_shortcuts_and_are_length_invariant() -> None:
    expected_keys = {
        "spec_flatness",
        "spec_entropy",
        "spec_centroid",
        "band_0_25",
        "band_25_50",
        "band_50_75",
        "band_75_100",
        "std_nll",
        "high_nll_frac",
    }

    for length in (2, 3, 7, 16, 48, 96):
        vec = [1.0 + 0.5 * math.sin(2.0 * math.pi * 0.1 * i) for i in range(length)]
        feats = extract_intra_line_spectral_features(vec)
        assert set(feats.keys()) == expected_keys
        for forbidden in FORBIDDEN_LENGTH_SHORTCUT_FEATURES:
            assert forbidden not in feats
        band_sum = feats["band_0_25"] + feats["band_25_50"] + feats["band_50_75"] + feats["band_75_100"]
        assert band_sum == pytest.approx(1.0, abs=1e-9)
        assert 0.0 <= feats["spec_flatness"] <= 1.0 + 1e-9
        assert 0.0 <= feats["spec_entropy"] <= 1.0 + 1e-9

    # Pure Nyquist alternating wave puts nearly 100% energy into top fractional band
    nyquist = [2.0 if i % 2 == 0 else 0.0 for i in range(32)]
    nyq_feats = extract_intra_line_spectral_features(nyquist)
    assert nyq_feats["band_75_100"] > 0.99
    assert nyq_feats["spec_centroid"] > 0.95

    # Normalized-frequency length invariance: slow wave at 10% Nyquist across L=20 vs L=80
    slow_20 = [math.cos(2.0 * math.pi * (0.05 * i)) for i in range(20)]
    slow_80 = [math.cos(2.0 * math.pi * (0.05 * i)) for i in range(80)]
    f20 = extract_intra_line_spectral_features(slow_20)
    f80 = extract_intra_line_spectral_features(slow_80)
    assert f20["band_0_25"] > 0.95
    assert f80["band_0_25"] > 0.95
    assert abs(f20["spec_centroid"] - f80["spec_centroid"]) < 0.06


def test_spectral_line_gate_rejects_forbidden_length_shortcut_features() -> None:
    prior = _make_dummy_prior()
    for bad_feat in ("log_num_tokens", "peak_to_med_power", "num_tokens"):
        with pytest.raises(ValueError, match="length-shortcut"):
            SpectralLineGate(
                prior=prior,
                weights=[1.0, 0.5],
                bias=0.0,
                means=[0.0, 0.0],
                stds=[1.0, 1.0],
                feature_names=("lh", bad_feat),
            )

        with pytest.raises(ValueError, match="length-shortcut"):
            SpectralLineGate.fit_disjoint(
                [
                    {
                        "seed": 100,
                        "lines": [
                            {"mean_nll": 1.0, "token_nlls": [1.0, 1.1, 0.9, 1.0], "is_causal": False},
                            {"mean_nll": 3.5, "token_nlls": [0.2, 0.3, 10.0, 3.5], "is_causal": True},
                        ],
                    }
                ],
                prior=prior,
                feature_names=("lh", bad_feat),
            )


def test_spectral_line_gate_disjoint_seed_enforcement_and_json_roundtrip(tmp_path: Path) -> None:
    prior = _make_dummy_prior(cal_seeds=(960, 961, 962))
    episodes: list[dict[str, Any]] = []
    rng = random.Random(7)
    for seed in range(1000, 1012):
        lines: list[dict[str, Any]] = []
        for idx in range(6):
            if seed % 2 == 1 and idx == 3:
                # Concentrated semantic shock waveform
                toks = [0.2, 0.3, 0.25, 0.2, 11.5, 13.0, 0.3, 0.2]
                lines.append(
                    {
                        "mean_nll": sum(toks) / len(toks),
                        "token_nlls": toks,
                        "is_causal": True,
                    }
                )
            else:
                # Flat broadband telemetry noise
                toks = [1.2 + rng.uniform(-0.35, 0.35) for _ in range(10)]
                lines.append(
                    {
                        "mean_nll": sum(toks) / len(toks),
                        "token_nlls": toks,
                        "is_causal": False,
                    }
                )
        episodes.append({"seed": seed, "lines": lines})

    # Overlapping eval seed during fit must raise ValueError
    with pytest.raises(ValueError, match="overlap"):
        SpectralLineGate.fit_disjoint(
            episodes,
            prior=prior,
            eval_seeds_for_disjoint_check=(1005, 3000),
        )

    # Overlapping prior calibration seed during fit must raise ValueError
    with pytest.raises(ValueError, match="overlap"):
        SpectralLineGate.fit_disjoint(
            episodes,
            prior=prior,
            eval_seeds_for_disjoint_check=(961, 3000),
        )

    gate = SpectralLineGate.fit_disjoint(
        episodes,
        prior=prior,
        eval_seeds_for_disjoint_check=tuple(range(3000, 3040)),
        model="unit-test-model",
    )
    gate.assert_disjoint_from(tuple(range(3000, 3040)))
    with pytest.raises(ValueError, match="training seeds"):
        gate.assert_disjoint_from((1000,))
    with pytest.raises(ValueError, match="calibration seeds"):
        gate.assert_disjoint_from((960,))

    # JSON persistence round-trip
    out_file = gate.save_json(tmp_path / "spectral_gate.json")
    loaded = SpectralLineGate.load_json(out_file)
    assert loaded.feature_names == DEFAULT_SPECTRAL_FEATURES
    assert loaded.training_seeds == gate.training_seeds
    assert loaded.prior.calibration_seeds == prior.calibration_seeds
    assert loaded.weights == pytest.approx(gate.weights, abs=1e-12)
    assert loaded.bias == pytest.approx(gate.bias, abs=1e-12)

    # Identical online scoring after reload
    gate.reset()
    loaded.reset()
    shock_toks = [0.2, 0.25, 0.2, 0.3, 12.0, 12.5, 0.2, 0.2]
    noise_toks = [1.2, 1.3, 1.1, 1.25, 1.15, 1.22, 1.18, 1.28]
    for toks in (noise_toks, shock_toks):
        m = sum(toks) / len(toks)
        lh1, z1, lat1 = gate.score_line_with_tokens(m, toks)
        lh2, z2, lat2 = loaded.score_line_with_tokens(m, toks)
        assert lh1 == pytest.approx(lh2, abs=1e-12)
        assert z1 == pytest.approx(z2, abs=1e-12)
        assert lat1 == lat2
    assert lat1 is True


def test_spectral_line_gate_heldout_parity_on_cached_exp1_artifact_if_present() -> None:
    exp1_path = _REPO_ROOT / "runs" / "colab_exp1_qwen3_4b" / "scored_lines.jsonl"
    if not exp1_path.is_file():
        pytest.skip("Local gitignored Exp 1 artifact not present")

    all_eps = [json.loads(line) for line in exp1_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_eps = [ep for ep in all_eps if 3000 <= int(ep["seed"]) <= 3019]
    eval_eps = [ep for ep in all_eps if 3020 <= int(ep["seed"]) <= 3039]
    assert len(train_eps) == 20 and len(eval_eps) == 20

    gate = SpectralLineGate.fit_disjoint(
        train_eps,
        prior=None,
        eval_seeds_for_disjoint_check=[int(ep["seed"]) for ep in eval_eps],
        model="Qwen/Qwen3-4B",
    )

    clear_max: list[float] = []
    fog_max: list[float] = []
    for ep in eval_eps:
        gate.reset()
        scores: list[float] = []
        for ln in ep["lines"]:
            _lh, z, _lat = gate.score_line_with_tokens(
                float(ln["mean_nll"]),
                ln.get("token_nlls", ()),
                truncated=bool(ln.get("truncated", False)),
            )
            if math.isfinite(z):
                scores.append(z)
        ep_max = max(scores)
        if ep["regime"] == "clear":
            clear_max.append(ep_max)
        else:
            fog_max.append(ep_max)

    # Strict held-out 3020..3039 separation (verified offline: 1.000 EpROC, 0% FPR@100%Rec)
    assert min(fog_max) > max(clear_max)


# ---------------------------------------------------------------------------
# 2. Scale 2: Cross-Step AC Spectrum on lhopital_gym
# ---------------------------------------------------------------------------


def test_cross_step_ac_spectrum_separates_lhopital_gym_regimes() -> None:
    fog_detected = 0
    spike_fp = 0
    osc_fp = 0

    for regime in LHopitalRegime:
        for i in range(10):
            env = LHopitalStreamEnv()
            obs = env.reset(LHopitalConfig(seed=5000 + i, regime=regime, snr=0.80, max_steps=8))
            for _ in range(4):
                if obs.done:
                    break
                obs, *_ = env.step(LHopitalAction.ADVANCE)
            pts = parse_drain_points(obs.cumulative_trace_lines)
            rates = [pts[k - 1][1] - pts[k][1] for k in range(1, len(pts))]
            spec = compute_cross_step_ac_spectrum(rates, window=8)
            is_lf_dominant = spec["ac_lf_ratio"] > spec["ac_hf_ratio"]

            if regime == LHopitalRegime.COUPLED_DRIFT_FOG:
                fog_detected += int(is_lf_dominant)
                assert spec["ac_lf_hf_ratio"] > 1.5
            elif regime == LHopitalRegime.PRECONDITION_SPIKE_CLEAR:
                spike_fp += int(is_lf_dominant)
                assert spec["ac_lf_hf_ratio"] < 1.0
            elif regime == LHopitalRegime.OSCILLATING_BURST_CLEAR:
                osc_fp += int(is_lf_dominant)
                assert spec["ac_hf_ratio"] > 0.85

    assert fog_detected == 10  # 100% Fog Recall
    assert spike_fp == 0       # 0% Precondition-Spike FPR
    assert osc_fp == 0         # 0% Oscillating-Burst FPR


# ---------------------------------------------------------------------------
# 3. BPE-Safe Incremental KV-Cache Exactness + Fallback + PEFT disable_adapter()
# ---------------------------------------------------------------------------


def test_hf_online_trace_scorer_incremental_kv_exactness_and_peft_disable_adapter() -> None:
    task_block = "[TASK]\ntask_id: kv-exact-01\nservice: checkout-api\ntarget_version: 2.4.1"
    step_batches = [
        [
            "ts=1 seq=1 step=0 id=e1 sub=heartbeat status=\"ok\" load=0.12",
            "ts=2 seq=2 step=0 id=e2 sub=metrics cpu_pct=24.1 p95_latency_ms=41.0",
        ],
        [
            "ts=3 seq=3 step=1 id=e3 sub=config precedence_active=\"env_first\" source_layer=\"env\"",
        ],
        [
            "ts=4 seq=4 step=2 id=e4 sub=runtime gc_pressure=\"low\" heap_mb=128",
            "ts=5 seq=5 step=2 id=e5 sub=tracing trace_id=\"abcd1234\" span=\"release\"",
        ],
        [
            "ts=6 seq=6 step=3 id=e6 sub=heartbeat status=\"ok\" load=0.14",
        ],
    ]

    model_kv = _TinyAutoregressivePEFTModel()
    model_full = _TinyAutoregressivePEFTModel()
    tok_kv = _TinyOffsetTokenizer()
    tok_full = _TinyOffsetTokenizer()

    scorer_kv = HFOnlineTraceScorer(
        model_id="tiny-peft-causal",
        model=model_kv,
        tokenizer=tok_kv,
        max_seq_len=512,
        nll_chunk_size=16,
        use_incremental_kv=True,
        _torch_module=_TinyTorch,
    )
    scorer_full = HFOnlineTraceScorer(
        model_id="tiny-peft-causal",
        model=model_full,
        tokenizer=tok_full,
        max_seq_len=512,
        nll_chunk_size=16,
        use_incremental_kv=False,
        _torch_module=_TinyTorch,
    )

    cumulative: list[str] = []
    kv_prefill_total = 0
    full_prefill_total = 0
    final_ep_tokens = 0

    for step_idx, new_lines in enumerate(step_batches):
        start_idx = len(cumulative)
        cumulative.extend(new_lines)

        b_kv = scorer_kv.score_new_lines(
            task_block=task_block,
            cumulative_lines=cumulative,
            start_line_index=start_idx,
            step_index=step_idx,
        )
        b_full = scorer_full.score_new_lines(
            task_block=task_block,
            cumulative_lines=cumulative,
            start_line_index=start_idx,
            step_index=step_idx,
        )

        kv_prefill_total += b_kv.effective_prefill_tokens
        full_prefill_total += b_full.effective_prefill_tokens
        final_ep_tokens = b_kv.episode_tokens

        assert b_kv.kv_cache_hit is (step_idx > 0)
        assert b_full.kv_cache_hit is False
        assert len(b_kv.scored_lines) == len(b_full.scored_lines) == len(new_lines)

        for sl_kv, sl_full in zip(b_kv.scored_lines, b_full.scored_lines):
            assert sl_kv.mean_nll == pytest.approx(sl_full.mean_nll, abs=1e-4)
            assert sl_kv.max_nll == pytest.approx(sl_full.max_nll, abs=1e-4)
            assert sl_kv.num_tokens == sl_full.num_tokens
            assert len(sl_kv.token_nlls) == len(sl_full.token_nlls)
            for t_kv, t_full in zip(sl_kv.token_nlls, sl_full.token_nlls):
                assert t_kv == pytest.approx(t_full, abs=1e-4)

    # Strict O(N) vs O(T*N) prefill reduction
    assert kv_prefill_total == final_ep_tokens
    assert kv_prefill_total < full_prefill_total
    assert scorer_kv.kv_cache_hits == len(step_batches) - 1
    assert scorer_kv.kv_cache_fallbacks == 0

    # PEFT disable_adapter() was entered on EVERY sensory forward pass and restored afterward
    assert model_kv.adapter_active_forward_calls == 0
    assert model_kv.base_forward_calls == len(step_batches)
    assert model_kv._adapter_enabled is True
    assert model_full.adapter_active_forward_calls == 0
    assert model_full.base_forward_calls == len(step_batches)

    # Episode reset clears KV cache cleanly
    scorer_kv.reset_episode()
    assert scorer_kv._cached_input_ids == []
    assert scorer_kv._cached_past_key_values is None


def test_hf_online_trace_scorer_falls_back_cleanly_on_bpe_merge_and_max_seq_len() -> None:
    task_block = "[TASK]\ntask_id: bpe-fallback\nservice: auth"
    lines_step0 = ["ts=1 seq=1 step=0 id=e1 sub=heartbeat status=\"ok\""]
    lines_step1 = lines_step0 + ["ts=2 seq=2 step=1 id=e2 sub=config MERGE_TRIGGER=true"]

    model_kv = _TinyAutoregressivePEFTModel()
    model_full = _TinyAutoregressivePEFTModel()
    tok_kv = _TinyOffsetTokenizer(merge_trigger_substring="MERGE_TRIGGER")
    tok_full = _TinyOffsetTokenizer(merge_trigger_substring="MERGE_TRIGGER")

    scorer_kv = HFOnlineTraceScorer(
        model_id="tiny-bpe-test",
        model=model_kv,
        tokenizer=tok_kv,
        max_seq_len=512,
        use_incremental_kv=True,
        _torch_module=_TinyTorch,
    )
    scorer_full = HFOnlineTraceScorer(
        model_id="tiny-bpe-test",
        model=model_full,
        tokenizer=tok_full,
        max_seq_len=512,
        use_incremental_kv=False,
        _torch_module=_TinyTorch,
    )

    scorer_kv.score_new_lines(
        task_block=task_block, cumulative_lines=lines_step0, start_line_index=0, step_index=0
    )
    scorer_full.score_new_lines(
        task_block=task_block, cumulative_lines=lines_step0, start_line_index=0, step_index=0
    )

    b_kv = scorer_kv.score_new_lines(
        task_block=task_block, cumulative_lines=lines_step1, start_line_index=1, step_index=1
    )
    b_full = scorer_full.score_new_lines(
        task_block=task_block, cumulative_lines=lines_step1, start_line_index=1, step_index=1
    )
    assert b_kv.kv_cache_hit is False
    assert scorer_kv.kv_cache_fallbacks == 1
    assert b_kv.scored_lines[0].mean_nll == pytest.approx(b_full.scored_lines[0].mean_nll, abs=1e-4)

    # Also verify max_seq_len ceiling triggers clean non-KV fallback without error
    scorer_small = HFOnlineTraceScorer(
        model_id="tiny-trunc",
        model=_TinyAutoregressivePEFTModel(),
        tokenizer=_TinyOffsetTokenizer(),
        max_seq_len=12,
        use_incremental_kv=True,
        _torch_module=_TinyTorch,
    )
    b_trunc = scorer_small.score_new_lines(
        task_block=task_block, cumulative_lines=lines_step1, start_line_index=0, step_index=0
    )
    assert b_trunc.seq_truncated is True
    assert scorer_small._cached_past_key_values is None


# ---------------------------------------------------------------------------
# 4. Disjoint Oracle SFT Dataset, Assistant-Only -100 Masking & Stage 2A/2B-1 Integration
# ---------------------------------------------------------------------------


def test_stage2b1_seed_disjointness_rejects_reserved_and_overlapping_seeds() -> None:
    # Valid disjoint ranges pass
    validate_disjoint_stage2b1_seeds(
        cal_seeds=range(960, 1000),
        train_seeds=range(1000, 1160),
        val_seeds=range(1200, 1220),
    )

    # Reserved Stage 2A cal (2980..2999) and eval (3000..3039) rejected in every split
    for bad_seed in (2980, 2999, 3000, 3039):
        assert bad_seed in ALL_RESERVED_SEEDS
        with pytest.raises(ValueError, match="reserved"):
            validate_disjoint_stage2b1_seeds(
                cal_seeds=[960], train_seeds=[bad_seed], val_seeds=[1200]
            )
        with pytest.raises(ValueError, match="reserved"):
            validate_disjoint_stage2b1_seeds(
                cal_seeds=[960], train_seeds=[1000], val_seeds=[bad_seed]
            )
        with pytest.raises(ValueError, match="reserved"):
            validate_disjoint_stage2b1_seeds(
                cal_seeds=[bad_seed], train_seeds=[1000], val_seeds=[1200]
            )

    # Cross-split overlaps rejected
    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_stage2b1_seeds(cal_seeds=[1000], train_seeds=[1000], val_seeds=[1200])
    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_stage2b1_seeds(cal_seeds=[960], train_seeds=[1000], val_seeds=[1000])

    # Trainer-side defense-in-depth guard
    with pytest.raises(ValueError, match="reserved"):
        assert_sft_splits_disjoint(
            [{"seed": 3005, "messages": []}],
            [{"seed": 1200, "messages": []}],
        )
    with pytest.raises(ValueError, match="share seeds"):
        assert_sft_splits_disjoint(
            [{"seed": 1005, "messages": []}],
            [{"seed": 1005, "messages": []}],
        )


def test_assistant_only_label_masking_and_cosine_warmup() -> None:
    tok = _SimpleDryRunTokenizer()
    target_json = '{"args":{},"command":"stage_release","horizon":"macro_commit","rationale":"stage release"}'
    messages = [
        {"role": "system", "content": "You are a release reliability agent."},
        {"role": "user", "content": "[TASK]\nservice: api\n[LATCHED_TRACE_EVENTS]\n(none)"},
        {"role": "assistant", "content": target_json},
    ]

    sample = build_masked_sft_example(tok, messages, max_seq_len=4096, enable_thinking=False)
    prompt_len = sample["prompt_len"]
    input_ids = sample["input_ids"]
    labels = sample["labels"]

    assert prompt_len > 0
    assert sample["completion_len"] > 0
    assert sample["truncated"] is False
    assert "<think>\n\n</think>\n\n" in sample["prefix_text"]
    assert all(lbl == -100 for lbl in labels[:prompt_len])
    assert labels[prompt_len:] == input_ids[prompt_len:]
    assert all(lbl != -100 for lbl in labels[prompt_len:])

    decoded_target = tok.decode(labels[prompt_len:], skip_special_tokens=True)
    assert decoded_target == target_json

    # Cosine warmup schedule sanity
    assert cosine_warmup_lr_multiplier(0, warmup_steps=4, total_steps=20) == pytest.approx(0.25)
    assert cosine_warmup_lr_multiplier(3, warmup_steps=4, total_steps=20) == pytest.approx(1.0)
    assert cosine_warmup_lr_multiplier(20, warmup_steps=4, total_steps=20) == pytest.approx(0.0, abs=1e-9)


def test_build_sft_data_dry_run_trainer_and_stage2a_spectral_kv_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "stage2b1_sft_data"
    manifest = build_stage2b1_sft_dataset(
        output_dir=data_dir,
        cal_seed_start=960,
        cal_episodes=8,
        train_seed_start=1000,
        train_episodes=12,
        val_seed_start=1200,
        val_episodes=4,
        sensor_backend="mock",
        a4_modes=("latched_trace", "structured_latch"),
        gate_type="spectral",
        use_incremental_kv=True,
    )

    assert (data_dir / "train_sft.jsonl").is_file()
    assert (data_dir / "val_sft.jsonl").is_file()
    assert (data_dir / "positional_prior.json").is_file()
    assert (data_dir / "spectral_gate.json").is_file()
    assert (data_dir / "dataset_manifest.json").is_file()

    assert manifest["splits"]["train"]["oracle_pass_rate"] == 1.0
    assert manifest["splits"]["val"]["oracle_pass_rate"] == 1.0
    assert manifest["splits"]["train"]["kv_prefill_reduction_pct"] > 0.0
    assert manifest["splits"]["train"]["examples_by_mode"]["latched_trace"] > 0
    assert manifest["splits"]["train"]["examples_by_mode"]["structured_latch"] > 0

    # Dry-run trainer verifies schema, seed disjointness, and -100 assistant-only masking
    train_out = tmp_path / "stage2b1_lora_dryrun"
    dry_metrics = train_stage2b1_lora(
        train_jsonl=data_dir / "train_sft.jsonl",
        val_jsonl=data_dir / "val_sft.jsonl",
        output_dir=train_out,
        dry_run=True,
    )
    assert dry_metrics["mode"] == "dry_run"
    assert dry_metrics["train_check"]["assistant_only_masking_verified"] is True
    assert dry_metrics["val_check"]["assistant_only_masking_verified"] is True
    assert dry_metrics["train_check"]["target_json_valid_rate"] == 1.0
    assert dry_metrics["val_check"]["target_json_valid_rate"] == 1.0
    assert (train_out / "train_metrics.json").is_file()

    # Evaluate SpectralLineGate through scripts/run_a4_stage2a.py on unseen canonical 3000..3007
    spectral_json = data_dir / "spectral_gate.json"
    rep_kv = run_stage2a_benchmark(
        a4_mode="structured_latch",
        policy_backend="mock",
        gate_type="spectral",
        spectral_gate_json=spectral_json,
        use_incremental_kv=True,
        episodes=8,
        seed_start=3000,
        output_dir=tmp_path / "eval_spectral_kv",
    )
    rep_nokv = run_stage2a_benchmark(
        a4_mode="structured_latch",
        policy_backend="mock",
        gate_type="spectral",
        spectral_gate_json=spectral_json,
        use_incremental_kv=False,
        episodes=8,
        seed_start=3000,
        output_dir=tmp_path / "eval_spectral_nokv",
    )

    assert rep_kv["gate_config"]["gate_type"] == "spectral"
    assert rep_kv["pass_rates"] == rep_nokv["pass_rates"]
    assert rep_kv["mean_rewards"] == rep_nokv["mean_rewards"]
    assert rep_kv["stage2a_metrics"]["trace_filtering"]["kv_cache_hits"] > 0
    assert rep_nokv["stage2a_metrics"]["trace_filtering"]["kv_cache_hits"] == 0
    assert (
        rep_kv["token_accounting"]["sensor_prefill_tokens"]
        < rep_nokv["token_accounting"]["sensor_prefill_tokens"]
    )
    assert (tmp_path / "eval_spectral_kv" / "spectral_gate.json").is_file()

    # Attempting to evaluate spectral_gate.json on its own training seeds must fail fast
    with pytest.raises(ValueError, match="overlap"):
        run_stage2a_benchmark(
            a4_mode="structured_latch",
            policy_backend="mock",
            gate_type="spectral",
            spectral_gate_json=spectral_json,
            episodes=4,
            seed_start=1000,
        )


# ---------------------------------------------------------------------------
# 5. Colab Notebook Safety & Completeness Checks
# ---------------------------------------------------------------------------


def test_colab_exp2b1_notebook_safety_and_structure() -> None:
    nb_path = _REPO_ROOT / "notebooks" / "colab_exp2b1_sft_warmstart.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert nb["metadata"]["accelerator"] == "GPU"
    assert len(nb["cells"]) == 4

    all_src = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    # Never reinstall torch, never pull trl or bitsandbytes
    assert "pip\", \"install\", \"-q\", \"-U\", \"torch" not in all_src
    assert "pip install torch" not in all_src
    assert "\"trl\"" not in all_src
    assert "\"bitsandbytes\"" not in all_src

    # Required safety & pipeline elements
    assert "\"peft\"" in all_src
    assert "GITHUB_TOKEN" in all_src
    assert "finally:" in all_src
    assert "del token, auth_url" in all_src
    assert "sha256sum" in all_src and "CONTRACTS.sha256" in all_src
    assert "scripts/build_stage2b1_sft_data.py" in all_src
    assert "scripts/train_stage2b1_sft.py" in all_src
    assert "scripts/run_a4_stage2a.py" in all_src
    assert "--adapter-path" in all_src
    assert "--gate-type" in all_src and "\"spectral\"" in all_src
    assert "--verify-kv-parity" in all_src
    assert "--skip-unlatched-silent-fog-episodes" in all_src
    assert "runtime.unassign()" in all_src


# ---------------------------------------------------------------------------
# 6. Pre-GPU Audit Hardening Tests (Qwen3 EOS Masking, Unlatched Fog Filter, KV Parity)
# ---------------------------------------------------------------------------


class _Qwen3SimTokenizer(_SimpleDryRunTokenizer):
    """Simulates real Qwen3 `apply_chat_template(..., enable_thinking=False)` variants.

    Variant `include_empty_think_in_full=True`:
      `add_generation_prompt=False` emits `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{content}<|im_end|>\\n`
    Variant `include_empty_think_in_full=False`:
      `add_generation_prompt=True` emits `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`,
      while `add_generation_prompt=False` omits `<think>` and emits `<|im_start|>assistant\\n{content}<|im_end|>\\n`.
    """

    eos_token: str = "<|im_end|>"
    eos_token_id: int = 151645

    def __init__(self, *, include_empty_think_in_full: bool) -> None:
        super().__init__()
        self._include_empty_think_in_full = bool(include_empty_think_in_full)
        self._vocab = {"<pad>": 0, "<unk>": 1, "<|im_end|>": 151645, "<|im_start|>": 151644}
        self._id_to_tok = {v: k for k, v in self._vocab.items()}

    def _intern(self, tok: str) -> int:
        tid = self._vocab.get(tok)
        if tid is None:
            tid = 10 + len(self._vocab)
            self._vocab[tok] = tid
            self._id_to_tok[tid] = tok
        return tid

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        if tokenize:
            raise ValueError("Use tokenize=False")
        parts: list[str] = []
        for idx, m in enumerate(messages):
            role = m["role"]
            content = m["content"]
            is_last_assistant = (idx == len(messages) - 1) and (role == "assistant")
            if is_last_assistant and (not enable_thinking) and self._include_empty_think_in_full:
                parts.append(
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n"
                )
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if not enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                parts.append("<|im_start|>assistant\n")
        return "".join(parts)


@pytest.mark.parametrize("include_empty_think_in_full", [True, False])
def test_qwen3_chat_template_eos_and_think_masking(include_empty_think_in_full: bool) -> None:
    tok = _Qwen3SimTokenizer(include_empty_think_in_full=include_empty_think_in_full)
    target_json = (
        '{"args":{"sync":true},"command":"probe_worker","horizon":"micro_probe",'
        '"rationale":"sync worker policy revision and checksum after observed worker anomaly"}'
    )
    messages = [
        {"role": "system", "content": "Respond ONLY with valid JSON."},
        {"role": "user", "content": "[LATCHED_TRACE_EVENTS]\n- step=1 line=24 lh=2.76 | sub=worker"},
        {"role": "assistant", "content": target_json},
    ]

    sample = build_masked_sft_example(tok, messages, max_seq_len=4096, enable_thinking=False)
    prompt_len = int(sample["prompt_len"])
    input_ids = sample["input_ids"]
    labels = sample["labels"]

    # Everything up to and including `<think>\n\n</think>\n\n` is masked to -100
    assert prompt_len > 0
    assert all(lbl == -100 for lbl in labels[:prompt_len])
    masked_prompt_text = tok.decode(input_ids[:prompt_len], skip_special_tokens=False)
    assert masked_prompt_text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # Assistant JSON tokens PLUS closing `<|im_end|>` EOS are unmasked (!= -100), with zero stray post-EOS newline
    unmasked_labels = labels[prompt_len:]
    assert unmasked_labels == input_ids[prompt_len:]
    assert all(lbl != -100 for lbl in unmasked_labels)
    assert unmasked_labels[-1] == tok.eos_token_id
    assert tok.decode(unmasked_labels, skip_special_tokens=False) == f"{target_json}<|im_end|>"
    assert tok.decode(unmasked_labels, skip_special_tokens=True) == target_json


def test_build_sft_data_skips_unlatched_silent_fog_episodes_by_default(tmp_path: Path) -> None:
    # Setting lhopital_threshold=999.0 guarantees ZERO latched events across all Foggy episodes,
    # triggering silent-fog probes with latched_count==0 and last_exit_code==0.
    dir_skip = tmp_path / "sft_skip_unlatched"
    manifest_skip = build_stage2b1_sft_dataset(
        output_dir=dir_skip,
        cal_seed_start=960,
        cal_episodes=4,
        train_seed_start=1000,
        train_episodes=12,
        val_seed_start=1200,
        val_episodes=4,
        sensor_backend="mock",
        a4_modes=("structured_latch",),
        gate_type="lhopital",
        lhopital_threshold=999.0,
        skip_unlatched_silent_fog_episodes=True,
    )
    tr_skip = manifest_skip["splits"]["train"]
    assert tr_skip["skipped_unlatched_silent_fog_episodes"] > 0
    assert len(tr_skip["skipped_unlatched_silent_fog_seeds"]) == tr_skip["skipped_unlatched_silent_fog_episodes"]
    assert tr_skip["episodes_kept"] == tr_skip["episodes_total"] - tr_skip["skipped_unlatched_silent_fog_episodes"]

    # Verify ZERO records in train_sft.jsonl ask the policy to micro-probe on `(none)` latch with exit_code 0
    kept_recs = [
        json.loads(line)
        for line in (dir_skip / "train_sft.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for rec in kept_recs:
        user_text = rec["messages"][-2]["content"]
        if rec["horizon"] == "micro_probe" and rec["latched_count"] == 0:
            assert "last_exit_code: 0" not in user_text

    # Disabling the safeguard retains all episodes
    dir_keep = tmp_path / "sft_keep_unlatched"
    manifest_keep = build_stage2b1_sft_dataset(
        output_dir=dir_keep,
        cal_seed_start=960,
        cal_episodes=4,
        train_seed_start=1000,
        train_episodes=12,
        val_seed_start=1200,
        val_episodes=4,
        sensor_backend="mock",
        a4_modes=("structured_latch",),
        gate_type="lhopital",
        lhopital_threshold=999.0,
        skip_unlatched_silent_fog_episodes=False,
    )
    assert manifest_keep["splits"]["train"]["skipped_unlatched_silent_fog_episodes"] == 0
    assert manifest_keep["splits"]["train"]["episodes_kept"] == 12


def test_verify_incremental_kv_parity_passes_and_aborts_on_drift() -> None:
    cfg = EpisodeConfig(
        seed=960,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
        snr_noise_ratio=0.50,
        max_steps=12,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
    )

    _TinyTensor.clone_calls = 0
    good_model = _TinyAutoregressivePEFTModel(corrupt_kv_delta=0.0)
    good_scorer = HFOnlineTraceScorer(
        model_id="tiny-dynamic-cache",
        model=good_model,
        tokenizer=_TinyOffsetTokenizer(),
        max_seq_len=2048,
        use_incremental_kv=True,
        _torch_module=_TinyTorch,
    )
    parity = verify_incremental_kv_parity(good_scorer, cfg, max_abs_diff_tolerance=0.05)
    assert parity["checked"] is True
    assert parity["passed"] is True
    assert parity["kv_cache_hits"] >= 1
    assert parity["kv_prefill_tokens"] < parity["full_prefill_tokens"]
    assert parity["max_abs_mean_nll_diff"] < 1e-4
    # Confirm _detach_clone copied 1-token last_logit instead of pinning full logits buffer
    assert _TinyTensor.clone_calls >= 2
    assert good_scorer._cached_past_key_values is None  # cleaned up after parity check

    # Verify DynamicCache.get_seq_length() mismatch triggers safe fallback
    good_scorer.score_new_lines(
        task_block="[TASK]\ntask_id: t1",
        cumulative_lines=["ts=1 seq=1 step=0 id=e1 sub=heartbeat ok=true"],
        start_line_index=0,
        step_index=0,
    )
    assert isinstance(good_scorer._cached_past_key_values, _TinyDynamicCache)
    good_scorer._cached_past_key_values.seq_len += 7  # corrupt cache length
    b_fb = good_scorer.score_new_lines(
        task_block="[TASK]\ntask_id: t1",
        cumulative_lines=[
            "ts=1 seq=1 step=0 id=e1 sub=heartbeat ok=true",
            "ts=2 seq=2 step=1 id=e2 sub=heartbeat ok=true",
        ],
        start_line_index=1,
        step_index=1,
    )
    assert b_fb.kv_cache_hit is False
    assert good_scorer.kv_cache_fallbacks >= 1

    # Deliberately drifted KV cache must abort immediately with RuntimeError
    bad_model = _TinyAutoregressivePEFTModel(corrupt_kv_delta=3.5)
    bad_scorer = HFOnlineTraceScorer(
        model_id="tiny-drifted-kv",
        model=bad_model,
        tokenizer=_TinyOffsetTokenizer(),
        max_seq_len=2048,
        use_incremental_kv=True,
        _torch_module=_TinyTorch,
    )
    with pytest.raises(RuntimeError, match="Incremental KV parity check FAILED"):
        verify_incremental_kv_parity(bad_scorer, cfg, max_abs_diff_tolerance=0.05)
