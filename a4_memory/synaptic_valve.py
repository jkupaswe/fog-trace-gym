"""Label-Free Two-Scale Spectral Synaptic Valve (`a4_memory.synaptic_valve`).

Implements a compact ~1K-parameter 2-layer MLP (`14 -> 32 (tanh) -> 16 (tanh) -> 3`:
`1,059` parameters) that ingests strictly length-invariant, zero-leakage two-scale
spectral features and emits three continuous control logits:
  - `w_logit` -> `p_write = sigmoid(w_logit)`: working-memory latch write gate (`FogRepoEnv`)
  - `alpha_logit` -> `alpha_decay = sigmoid(alpha_logit)`: adaptive synaptic trace modulation
  - `g_logit` -> `p_probe = sigmoid(g_logit)`: probe / lease-extension gate (`lhopital_gym` & urgency telemetry)

STRICT ZERO-LEAKAGE & ZERO-LENGTH-SHORTCUT INVARIANTS:
- Strictly forbids `log_num_tokens`, `num_tokens`, and `peak_to_med_power`.
- Feature standardization (`means`, `stds`) is strictly unsupervised across raw observable
  streams—never inspects `is_causal`, `is_distractor`, `regime`, `archetype`, or hidden state.
- Runs in pure Python 3.12 with exact analytical backpropagation and AdamW (zero `torch` or
  `numpy` required on CPU), with optional PyTorch conversion (`to_torch_module` /
  `from_torch_module`) and canonical JSON checkpointing (`synaptic_valve.json`) for seamless
  CPU/GPU parity.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from operator import mul
from pathlib import Path
import random
from typing import Any

from a4_memory.sensor import (
    PositionalPrior,
    PriorSeededLHopitalGate,
    ScoredTraceLine,
)
from a4_memory.spectral import (
    DEFAULT_SPECTRAL_FEATURES,
    FORBIDDEN_LENGTH_SHORTCUT_FEATURES,
    compute_cross_step_ac_spectrum,
    extract_intra_line_spectral_features,
)
from lhopital_gym.env import LHopitalAction, LHopitalObservation
from lhopital_gym.gates import LHopitalGate, parse_drain_points

VALVE_INTRA_FEATURES: tuple[str, ...] = DEFAULT_SPECTRAL_FEATURES
VALVE_CROSS_STEP_FEATURES: tuple[str, ...] = (
    "ac_lf_ratio",
    "ac_hf_ratio",
    "ac_lf_hf_ratio",
    "ac_flatness",
)
VALVE_FEATURE_NAMES: tuple[str, ...] = (*VALVE_INTRA_FEATURES, *VALVE_CROSS_STEP_FEATURES)
DEFAULT_VALVE_HIDDEN_DIMS: tuple[int, int] = (32, 16)
OUTPUT_HEAD_NAMES: tuple[str, str, str] = ("w_logit", "alpha_logit", "g_logit")
DEFAULT_VALVE_INIT_BIAS: tuple[float, float, float] = (-1.5, 0.0, -1.0)
_NORM_CLIP: float = 8.0
_LOGIT_CLIP: float = 20.0


def sigmoid(z: float) -> float:
    """Overflow-safe logistic sigmoid."""
    zc = max(-40.0, min(40.0, float(z)))
    if zc >= 0.0:
        return 1.0 / (1.0 + math.exp(-zc))
    ez = math.exp(zc)
    return ez / (1.0 + ez)


def bernoulli_log_prob(logit: float, action: int) -> float:
    """Numerically stable log Bernoulli(action | sigmoid(logit))."""
    z = float(logit)
    a = 1.0 if int(action) != 0 else 0.0
    # log p(a|z) = a*z - log(1 + exp(z))
    if z >= 0.0:
        softplus = z + math.log1p(math.exp(-min(z, 40.0)))
    else:
        softplus = math.log1p(math.exp(max(z, -40.0)))
    return a * z - softplus


def bernoulli_entropy(logit: float) -> float:
    """Binary Shannon entropy H(Bernoulli(sigmoid(logit))) in nats."""
    p = sigmoid(logit)
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def bernoulli_entropy_grad(logit: float) -> float:
    """Exact analytical derivative dH/dz = -z * p * (1 - p)."""
    z = max(-40.0, min(40.0, float(logit)))
    p = sigmoid(z)
    return -z * p * (1.0 - p)


def validate_valve_feature_names(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Validate valve feature names and reject all forbidden length-shortcut features."""
    feat_tuple = tuple(str(f) for f in feature_names)
    if not feat_tuple:
        raise ValueError("feature_names must be non-empty")
    forbidden = sorted(set(feat_tuple).intersection(FORBIDDEN_LENGTH_SHORTCUT_FEATURES))
    if forbidden:
        raise ValueError(
            f"TwoScaleSpectralSynapticValve forbids length-shortcut features: {forbidden}"
        )
    return feat_tuple


def sanitize_valve_feature_value(name: str, raw_val: float) -> float:
    """Sanitize a single observable feature value for stable MLP conditioning."""
    v = float(raw_val)
    if not math.isfinite(v):
        return 0.0
    if name == "ac_lf_hf_ratio":
        return math.log1p(min(max(0.0, v), 1e4))
    return v


def build_valve_feature_vector(
    *,
    lh: float,
    intra_features: Mapping[str, float],
    cross_step_features: Mapping[str, float],
    feature_names: Sequence[str] = VALVE_FEATURE_NAMES,
) -> list[float]:
    """Assemble an ordered raw feature vector from observable two-scale statistics."""
    vec: list[float] = []
    for name in feature_names:
        if name == "lh":
            raw = float(lh)
        elif name in intra_features:
            raw = float(intra_features[name])
        elif name in cross_step_features:
            raw = float(cross_step_features[name])
        else:
            raise KeyError(f"Missing valve feature {name!r} in observable feature maps")
        vec.append(sanitize_valve_feature_value(name, raw))
    return vec


def extract_lhopital_valve_features(
    pts: Sequence[tuple[int, int, float]],
    *,
    window: int = 8,
) -> dict[str, float]:
    """Map observable `lhopital_gym` drain telemetry `(tick, shards, ttl)` into the 14-dim valve schema.

    Uses strictly observable numeric telemetry:
      - `lh`: smooth proximity-weighted L'Hopital urgency ratio (`proj_ratio * proximity`)
        combining causal 3-step EMA of `df/dg` with smooth `g(t) -> 0` proximity weight.
      - Intra-window waveform shape & spectral features over observed drain rates `df/dg`.
      - Cross-step causal AC spectral ratios (`W=8`) over observed drain rates `df/dg`.

    Zero access to hidden regime, dynamics, or ground-truth labels.
    """
    dts: list[float] = []
    rates: list[float] = []
    for idx in range(1, len(pts)):
        _t0, s0, ttl0 = pts[idx - 1]
        _t1, s1, ttl1 = pts[idx]
        dg = float(ttl0 - ttl1)
        if dg <= 0.0:
            continue
        dts.append(dg)
        rates.append(max(0.0, float(s0 - s1)) / dg)

    if not pts or not rates or not dts:
        intra = extract_intra_line_spectral_features(())
        ac = compute_cross_step_ac_spectrum((), window=window)
        return {"lh": 0.0, **intra, **ac}

    _t_cur, cur_shards, cur_ttl = pts[-1]
    dt_est = sum(dts) / len(dts)
    ticks_to_expiry = max(0.0, float(cur_ttl)) / max(dt_est, 1e-4)

    # Causal 3-step EMA of drain velocity df/dg (alpha = 2 / (3 + 1) = 0.5)
    ema_v = rates[0]
    for v in rates[1:]:
        ema_v = 0.5 * v + 0.5 * ema_v

    proj_ttl_s = float(cur_shards) / max(ema_v, 1e-4)
    proj_ratio = proj_ttl_s / max(float(cur_ttl), 1e-4)
    # Smooth L'Hopital g(t) -> 0 proximity weight (high near expiry, tiny at >3x safety margin)
    proximity = 1.0 / (1.0 + (ticks_to_expiry / 6.5) ** 2)
    lh = min(10.0, max(0.0, proj_ratio * proximity))

    intra = extract_intra_line_spectral_features(rates)
    ac = compute_cross_step_ac_spectrum(rates, window=window)
    return {
        "lh": float(lh),
        **intra,
        **ac,
    }


@dataclass(frozen=True)
class ValveDecision:
    """Single stochastic binary valve decision recorded during a GRPO rollout."""

    raw_features: tuple[float, ...]
    head_index: int
    action: int
    old_logit: float
    old_prob: float
    old_log_prob: float
    step_index: int = 0
    line_index: int = -1


class TwoScaleSpectralSynapticValve:
    """Compact ~1K-param 2-layer MLP (`14 -> 32 (tanh) -> 16 (tanh) -> 3`) synaptic valve.

    Pure-Python analytical forward/backward enables fast CPU RLVR training and unit
    verification with zero `torch`/`numpy` dependency, while preserving exact weight
    interoperability with PyTorch on GPU via `to_torch_module()` / `from_torch_module()`
    and canonical JSON checkpoints.
    """

    def __init__(
        self,
        *,
        w1: Sequence[Sequence[float]],
        b1: Sequence[float],
        w2: Sequence[Sequence[float]],
        b2: Sequence[float],
        w3: Sequence[Sequence[float]],
        b3: Sequence[float],
        means: Sequence[float] | None = None,
        stds: Sequence[float] | None = None,
        feature_names: Sequence[str] = VALVE_FEATURE_NAMES,
    ) -> None:
        self._feature_names = validate_valve_feature_names(feature_names)
        in_dim = len(self._feature_names)

        self.w1: list[list[float]] = [[float(v) for v in row] for row in w1]
        self.b1: list[float] = [float(v) for v in b1]
        self.w2: list[list[float]] = [[float(v) for v in row] for row in w2]
        self.b2: list[float] = [float(v) for v in b2]
        self.w3: list[list[float]] = [[float(v) for v in row] for row in w3]
        self.b3: list[float] = [float(v) for v in b3]

        h1_dim = len(self.b1)
        h2_dim = len(self.b2)
        out_dim = len(self.b3)
        if h1_dim < 1 or h2_dim < 1 or out_dim != 3:
            raise ValueError(
                f"Invalid valve dimensions: h1={h1_dim}, h2={h2_dim}, out={out_dim} (expected out=3)"
            )
        if len(self.w1) != h1_dim or any(len(r) != in_dim for r in self.w1):
            raise ValueError(f"w1 must have shape ({h1_dim}, {in_dim})")
        if len(self.w2) != h2_dim or any(len(r) != h1_dim for r in self.w2):
            raise ValueError(f"w2 must have shape ({h2_dim}, {h1_dim})")
        if len(self.w3) != out_dim or any(len(r) != h2_dim for r in self.w3):
            raise ValueError(f"w3 must have shape ({out_dim}, {h2_dim})")

        if means is None:
            self.means: list[float] = [0.0] * in_dim
        else:
            if len(means) != in_dim:
                raise ValueError(f"means length {len(means)} != in_dim {in_dim}")
            self.means = [float(v) for v in means]

        if stds is None:
            self.stds: list[float] = [1.0] * in_dim
        else:
            if len(stds) != in_dim:
                raise ValueError(f"stds length {len(stds)} != in_dim {in_dim}")
            self.stds = []
            for idx, s in enumerate(stds):
                sv = float(s)
                if not math.isfinite(sv) or sv <= 0.0:
                    raise ValueError(
                        f"std for feature {self._feature_names[idx]!r} must be finite > 0, got {sv}"
                    )
                self.stds.append(sv)

        self._in_dim = in_dim
        self._h1_dim = h1_dim
        self._h2_dim = h2_dim

    @classmethod
    def create_random(
        cls,
        *,
        seed: int = 42,
        feature_names: Sequence[str] = VALVE_FEATURE_NAMES,
        hidden_dims: tuple[int, int] = DEFAULT_VALVE_HIDDEN_DIMS,
        init_bias: tuple[float, float, float] = DEFAULT_VALVE_INIT_BIAS,
    ) -> TwoScaleSpectralSynapticValve:
        """Create a deterministically seeded random valve with scalar sparsity bias prior."""
        feat_tuple = validate_valve_feature_names(feature_names)
        in_dim = len(feat_tuple)
        h1_dim, h2_dim = int(hidden_dims[0]), int(hidden_dims[1])
        rng = random.Random(int(seed))

        lim1 = math.sqrt(6.0 / (in_dim + h1_dim))
        lim2 = math.sqrt(6.0 / (h1_dim + h2_dim))
        lim3 = 0.15

        w1 = [[rng.uniform(-lim1, lim1) for _ in range(in_dim)] for _ in range(h1_dim)]
        b1 = [0.0] * h1_dim
        w2 = [[rng.uniform(-lim2, lim2) for _ in range(h1_dim)] for _ in range(h2_dim)]
        b2 = [0.0] * h2_dim
        w3 = [[rng.uniform(-lim3, lim3) for _ in range(h2_dim)] for _ in range(3)]
        b3 = [float(init_bias[0]), float(init_bias[1]), float(init_bias[2])]

        return cls(
            w1=w1,
            b1=b1,
            w2=w2,
            b2=b2,
            w3=w3,
            b3=b3,
            means=[0.0] * in_dim,
            stds=[1.0] * in_dim,
            feature_names=feat_tuple,
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    @property
    def input_dim(self) -> int:
        return self._in_dim

    @property
    def hidden_dims(self) -> tuple[int, int]:
        return (self._h1_dim, self._h2_dim)

    @property
    def num_parameters(self) -> int:
        return (
            self._h1_dim * self._in_dim
            + self._h1_dim
            + self._h2_dim * self._h1_dim
            + self._h2_dim
            + 3 * self._h2_dim
            + 3
        )

    def clone(self) -> TwoScaleSpectralSynapticValve:
        """Return an independent deep copy of all parameters and scaler statistics."""
        return TwoScaleSpectralSynapticValve(
            w1=[row[:] for row in self.w1],
            b1=self.b1[:],
            w2=[row[:] for row in self.w2],
            b2=self.b2[:],
            w3=[row[:] for row in self.w3],
            b3=self.b3[:],
            means=self.means[:],
            stds=self.stds[:],
            feature_names=self._feature_names,
        )

    def fit_unsupervised_scaler(self, raw_feature_rows: Sequence[Sequence[float]]) -> None:
        """Fit strictly unsupervised per-feature mean/std across observable feature vectors."""
        n = len(raw_feature_rows)
        if n == 0:
            raise ValueError("Cannot fit unsupervised scaler on empty feature rows")
        d = self._in_dim
        means = [sum(float(row[j]) for row in raw_feature_rows) / n for j in range(d)]
        stds: list[float] = []
        for j in range(d):
            mj = means[j]
            var = sum((float(row[j]) - mj) ** 2 for row in raw_feature_rows) / n
            sd = math.sqrt(max(0.0, var))
            stds.append(sd if sd > 1e-6 else 1.0)
        self.means = means
        self.stds = stds

    def standardize(self, raw_vec: Sequence[float]) -> list[float]:
        """Apply unsupervised z-score scaling with outlier clipping to `[-8, 8]`."""
        out: list[float] = []
        means = self.means
        stds = self.stds
        for j in range(self._in_dim):
            z = (float(raw_vec[j]) - means[j]) / stds[j]
            if not math.isfinite(z):
                z = 0.0
            elif z > _NORM_CLIP:
                z = _NORM_CLIP
            elif z < -_NORM_CLIP:
                z = -_NORM_CLIP
            out.append(z)
        return out

    def forward_with_cache(
        self,
        raw_vec: Sequence[float],
    ) -> tuple[tuple[float, float, float], tuple[list[float], list[float], list[float]]]:
        """Compute `(w_logit, alpha_logit, g_logit)` and intermediate activations for backprop."""
        x = self.standardize(raw_vec)
        tanh = math.tanh
        h1 = [tanh(b + sum(map(mul, row, x))) for row, b in zip(self.w1, self.b1)]
        h2 = [tanh(b + sum(map(mul, row, h1))) for row, b in zip(self.w2, self.b2)]
        l0 = max(-_LOGIT_CLIP, min(_LOGIT_CLIP, self.b3[0] + sum(map(mul, self.w3[0], h2))))
        l1 = max(-_LOGIT_CLIP, min(_LOGIT_CLIP, self.b3[1] + sum(map(mul, self.w3[1], h2))))
        l2 = max(-_LOGIT_CLIP, min(_LOGIT_CLIP, self.b3[2] + sum(map(mul, self.w3[2], h2))))
        return (l0, l1, l2), (x, h1, h2)

    def forward_logits(self, raw_vec: Sequence[float]) -> tuple[float, float, float]:
        logits, _cache = self.forward_with_cache(raw_vec)
        return logits

    def forward_probs(self, raw_vec: Sequence[float]) -> tuple[float, float, float]:
        w_l, a_l, g_l = self.forward_logits(raw_vec)
        return (sigmoid(w_l), sigmoid(a_l), sigmoid(g_l))

    def zero_grads(self) -> dict[str, Any]:
        """Allocate zero-initialized gradient buffers matching every MLP parameter."""
        return {
            "w1": [[0.0] * self._in_dim for _ in range(self._h1_dim)],
            "b1": [0.0] * self._h1_dim,
            "w2": [[0.0] * self._h1_dim for _ in range(self._h2_dim)],
            "b2": [0.0] * self._h2_dim,
            "w3": [[0.0] * self._h2_dim for _ in range(3)],
            "b3": [0.0] * 3,
        }

    def accumulate_backward(
        self,
        cache: tuple[list[float], list[float], list[float]],
        d_logits: tuple[float, float, float],
        grads: dict[str, Any],
    ) -> None:
        """Accumulate exact analytical gradients `dL/dtheta` from output logit gradients `d_logits`."""
        x, h1, h2 = cache
        dl0, dl1, dl2 = float(d_logits[0]), float(d_logits[1]), float(d_logits[2])
        if dl0 == 0.0 and dl1 == 0.0 and dl2 == 0.0:
            return

        gw3 = grads["w3"]
        gb3 = grads["b3"]
        w3 = self.w3
        dh2 = [0.0] * self._h2_dim
        for o_idx, dl in ((0, dl0), (1, dl1), (2, dl2)):
            if dl == 0.0:
                continue
            gb3[o_idx] += dl
            gw3_row = gw3[o_idx]
            w3_row = w3[o_idx]
            for j in range(self._h2_dim):
                gw3_row[j] += dl * h2[j]
                dh2[j] += dl * w3_row[j]

        gw2 = grads["w2"]
        gb2 = grads["b2"]
        w2 = self.w2
        dh1 = [0.0] * self._h1_dim
        for i in range(self._h2_dim):
            dz2 = dh2[i] * (1.0 - h2[i] * h2[i])
            if dz2 == 0.0:
                continue
            gb2[i] += dz2
            gw2_row = gw2[i]
            w2_row = w2[i]
            for j in range(self._h1_dim):
                gw2_row[j] += dz2 * h1[j]
                dh1[j] += dz2 * w2_row[j]

        gw1 = grads["w1"]
        gb1 = grads["b1"]
        for i in range(self._h1_dim):
            dz1 = dh1[i] * (1.0 - h1[i] * h1[i])
            if dz1 == 0.0:
                continue
            gb1[i] += dz1
            gw1_row = gw1[i]
            for j in range(self._in_dim):
                gw1_row[j] += dz1 * x[j]

    def to_torch_module(self) -> Any:  # pragma: no cover - optional GPU path
        """Export weights into an equivalent `torch.nn.Sequential` module (when `torch` is installed)."""
        import torch

        net = torch.nn.Sequential(
            torch.nn.Linear(self._in_dim, self._h1_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(self._h1_dim, self._h2_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(self._h2_dim, 3),
        )
        with torch.no_grad():
            net[0].weight.copy_(torch.tensor(self.w1, dtype=torch.float32))
            net[0].bias.copy_(torch.tensor(self.b1, dtype=torch.float32))
            net[2].weight.copy_(torch.tensor(self.w2, dtype=torch.float32))
            net[2].bias.copy_(torch.tensor(self.b2, dtype=torch.float32))
            net[4].weight.copy_(torch.tensor(self.w3, dtype=torch.float32))
            net[4].bias.copy_(torch.tensor(self.b3, dtype=torch.float32))
        return net

    @classmethod
    def from_torch_module(
        cls,
        net: Any,
        *,
        means: Sequence[float],
        stds: Sequence[float],
        feature_names: Sequence[str] = VALVE_FEATURE_NAMES,
    ) -> TwoScaleSpectralSynapticValve:  # pragma: no cover - optional GPU path
        """Import weights from a `torch.nn.Sequential` module created by `to_torch_module()`."""
        return cls(
            w1=net[0].weight.detach().cpu().tolist(),
            b1=net[0].bias.detach().cpu().tolist(),
            w2=net[2].weight.detach().cpu().tolist(),
            b2=net[2].bias.detach().cpu().tolist(),
            w3=net[4].weight.detach().cpu().tolist(),
            b3=net[4].bias.detach().cpu().tolist(),
            means=means,
            stds=stds,
            feature_names=feature_names,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": "two_scale_spectral_synaptic_valve_mlp",
            "feature_names": list(self._feature_names),
            "hidden_dims": [self._h1_dim, self._h2_dim],
            "output_heads": list(OUTPUT_HEAD_NAMES),
            "num_parameters": self.num_parameters,
            "means": [float(v) for v in self.means],
            "stds": [float(v) for v in self.stds],
            "w1": [[float(v) for v in row] for row in self.w1],
            "b1": [float(v) for v in self.b1],
            "w2": [[float(v) for v in row] for row in self.w2],
            "b2": [float(v) for v in self.b2],
            "w3": [[float(v) for v in row] for row in self.w3],
            "b3": [float(v) for v in self.b3],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TwoScaleSpectralSynapticValve:
        return cls(
            w1=data["w1"],
            b1=data["b1"],
            w2=data["w2"],
            b2=data["b2"],
            w3=data["w3"],
            b3=data["b3"],
            means=data.get("means"),
            stds=data.get("stds"),
            feature_names=tuple(str(f) for f in data.get("feature_names", VALVE_FEATURE_NAMES)),
        )

    def save_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Path | str) -> TwoScaleSpectralSynapticValve:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


class ValveAdamW:
    """Pure-Python decoupled AdamW optimizer with global L2 norm gradient clipping."""

    def __init__(
        self,
        valve: TwoScaleSpectralSynapticValve,
        *,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
    ) -> None:
        self._valve = valve
        self._lr = float(lr)
        self._beta1 = float(betas[0])
        self._beta2 = float(betas[1])
        self._eps = float(eps)
        self._weight_decay = float(weight_decay)
        self._max_grad_norm = float(max_grad_norm)
        self._step = 0
        self._m = valve.zero_grads()
        self._v = valve.zero_grads()

    @property
    def step_count(self) -> int:
        return self._step

    def step(self, grads: Mapping[str, Any], *, lr_override: float | None = None) -> float:
        """Apply one AdamW parameter update and return pre-clip global gradient L2 norm."""
        sq_norm = 0.0
        for key in ("w1", "w2", "w3"):
            for row in grads[key]:
                for g in row:
                    sq_norm += g * g
        for key in ("b1", "b2", "b3"):
            for g in grads[key]:
                sq_norm += g * g

        grad_norm = math.sqrt(sq_norm)
        clip_scale = 1.0
        if self._max_grad_norm > 0.0 and grad_norm > self._max_grad_norm:
            clip_scale = self._max_grad_norm / (grad_norm + 1e-12)

        self._step += 1
        lr = float(lr_override) if lr_override is not None else self._lr
        b1, b2, eps, wd = self._beta1, self._beta2, self._eps, self._weight_decay
        bc1 = 1.0 - b1**self._step
        bc2 = 1.0 - b2**self._step

        for key in ("w1", "w2", "w3"):
            p_mat = getattr(self._valve, key)
            g_mat = grads[key]
            m_mat = self._m[key]
            v_mat = self._v[key]
            for i in range(len(p_mat)):
                p_row, g_row, m_row, v_row = p_mat[i], g_mat[i], m_mat[i], v_mat[i]
                for j in range(len(p_row)):
                    g = g_row[j] * clip_scale
                    m_val = b1 * m_row[j] + (1.0 - b1) * g
                    v_val = b2 * v_row[j] + (1.0 - b2) * g * g
                    m_row[j] = m_val
                    v_row[j] = v_val
                    m_hat = m_val / bc1
                    v_hat = v_val / bc2
                    p_row[j] = p_row[j] * (1.0 - lr * wd) - lr * m_hat / (math.sqrt(v_hat) + eps)

        for key in ("b1", "b2", "b3"):
            p_vec = getattr(self._valve, key)
            g_vec = grads[key]
            m_vec = self._m[key]
            v_vec = self._v[key]
            for i in range(len(p_vec)):
                g = g_vec[i] * clip_scale
                m_val = b1 * m_vec[i] + (1.0 - b1) * g
                v_val = b2 * v_vec[i] + (1.0 - b2) * g * g
                m_vec[i] = m_val
                v_vec[i] = v_val
                m_hat = m_val / bc1
                v_hat = v_val / bc2
                p_vec[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)

        return grad_norm


class SynapticValveGate:
    """Strictly causal two-scale spectral synaptic valve gate for `FogRepoEnv` (`A4LatchAgentBackend`).

    Wraps `PriorSeededLHopitalGate` + causal `W=8` rolling `lh` stream buffer +
    `TwoScaleSpectralSynapticValve`. Computes all 14 unsupervised length-invariant features
    online per trace line and gates working-memory writes using `p_write = sigmoid(w_logit)`.

    Supports both:
    - Deterministic evaluation mode (`p_write >= threshold`, default `0.5`), and
    - Stochastic Bernoulli sampling mode (`set_stochastic(True, rng)`) recording exact
      `ValveDecision` trajectories for label-free GRPO training.
    """

    def __init__(
        self,
        *,
        prior: PositionalPrior,
        valve: TwoScaleSpectralSynapticValve,
        threshold: float = 0.5,
        eps: float = 0.50,
        ema_alpha: float = 0.20,
        window: int = 8,
        training_seeds: Collection[int] = (),
        unsupervised_scaler_seeds: Collection[int] = (),
        model: str = "unknown",
        protocol: str = "rlvr_grpo_synaptic_valve",
    ) -> None:
        if not (0.0 < float(threshold) < 1.0):
            raise ValueError(f"SynapticValveGate threshold must be in (0, 1), got {threshold}")
        if window < 4 or window % 2 != 0:
            raise ValueError(f"window must be an even integer >= 4, got {window}")

        self._valve = valve
        self._threshold = float(threshold)
        self._window = int(window)
        self._training_seeds = tuple(sorted({int(s) for s in training_seeds}))
        self._scaler_seeds = tuple(sorted({int(s) for s in unsupervised_scaler_seeds}))
        self._model = str(model)
        self._protocol = str(protocol)
        self._lhopital_gate = PriorSeededLHopitalGate(
            prior=prior,
            eps=eps,
            ema_alpha=ema_alpha,
            threshold=1.65,
        )
        self._lh_history: list[float] = []
        self._stochastic: bool = False
        self._rng: random.Random | None = None
        self._max_latched_per_rollout: int | None = None
        self._episode_decisions: list[ValveDecision] = []
        self._last_step_g_probs: list[float] = []

    @property
    def prior(self) -> PositionalPrior:
        return self._lhopital_gate.prior

    @property
    def valve(self) -> TwoScaleSpectralSynapticValve:
        return self._valve

    @property
    def lhopital_gate(self) -> PriorSeededLHopitalGate:
        return self._lhopital_gate

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._valve.feature_names

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def eps(self) -> float:
        return self._lhopital_gate.eps

    @property
    def ema_alpha(self) -> float:
        return self._lhopital_gate.ema_alpha

    @property
    def window(self) -> int:
        return self._window

    @property
    def training_seeds(self) -> tuple[int, ...]:
        return self._training_seeds

    @property
    def unsupervised_scaler_seeds(self) -> tuple[int, ...]:
        return self._scaler_seeds

    @property
    def model(self) -> str:
        return self._model

    @property
    def protocol(self) -> str:
        return self._protocol

    @property
    def max_last_step_g_prob(self) -> float:
        return max(self._last_step_g_probs) if self._last_step_g_probs else 0.0

    def assert_disjoint_from(self, eval_seeds: Collection[int]) -> None:
        """Raise `ValueError` if any eval seed overlaps training, scaler, or prior seeds."""
        eval_set = {int(s) for s in eval_seeds}
        train_overlap = sorted(set(self._training_seeds).intersection(eval_set))
        if train_overlap:
            raise ValueError(
                f"Out-of-sample synaptic valve violation: eval seeds {train_overlap} overlap "
                f"RLVR training seeds ({len(self._training_seeds)} seeds)"
            )
        scaler_overlap = sorted(set(self._scaler_seeds).intersection(eval_set))
        if scaler_overlap:
            raise ValueError(
                f"Out-of-sample synaptic valve violation: eval seeds {scaler_overlap} overlap "
                f"unsupervised scaler seeds ({len(self._scaler_seeds)} seeds)"
            )
        self._lhopital_gate.prior.assert_disjoint_from(eval_set)

    def set_stochastic(
        self,
        enabled: bool,
        rng: random.Random | None = None,
        *,
        max_latched_per_rollout: int | None = None,
    ) -> None:
        """Enable/disable stochastic Bernoulli rollout sampling for GRPO training.

        When `enabled=True` and `max_latched_per_rollout > 0`, `score_step_lines` caps
        each step's sampled latches to the top-`p_write` sampled lines so warm-bias
        exploration never bloats policy prompts or starves later steps. Never applies
        during deterministic evaluation (`enabled=False`).
        """
        self._stochastic = bool(enabled)
        self._rng = rng if rng is not None else (random.Random(0) if enabled else None)
        if enabled and max_latched_per_rollout is not None and int(max_latched_per_rollout) > 0:
            self._max_latched_per_rollout = int(max_latched_per_rollout)
        else:
            self._max_latched_per_rollout = None

    def consume_episode_decisions(self) -> list[ValveDecision]:
        """Return and clear all stochastic `ValveDecision` records from the current episode."""
        decisions = list(self._episode_decisions)
        self._episode_decisions = []
        return decisions

    def reset(self, prior: PositionalPrior | None = None) -> None:
        """Reset episode-local causal state and rolling `W=8` stream buffer."""
        self._lhopital_gate.reset(prior=prior)
        self._lh_history = []
        self._episode_decisions = []
        self._last_step_g_probs = []

    def score_line_with_tokens(
        self,
        mean_nll: float,
        token_nlls: Sequence[float],
        *,
        truncated: bool = False,
        precomputed_intra: Mapping[str, float] | None = None,
        step_index: int = 0,
        line_index: int = -1,
    ) -> tuple[float, float, bool, float, dict[str, float]]:
        """Score one trace line causally -> `(lh, p_write, latched, p_probe, all_14_features)`."""
        lh, _lh_latched = self._lhopital_gate.score_line(mean_nll, truncated=truncated)
        if truncated or not math.isfinite(float(mean_nll)):
            return 0.0, 0.0, False, 0.0, {}

        self._lh_history.append(float(lh))
        if len(self._lh_history) > self._window:
            self._lh_history = self._lh_history[-self._window :]

        intra = (
            dict(precomputed_intra)
            if precomputed_intra is not None
            else extract_intra_line_spectral_features(token_nlls)
        )
        cross_ac = compute_cross_step_ac_spectrum(self._lh_history, window=self._window)
        raw_vec = build_valve_feature_vector(
            lh=lh,
            intra_features=intra,
            cross_step_features=cross_ac,
            feature_names=self._valve.feature_names,
        )
        w_logit, _alpha_logit, g_logit = self._valve.forward_logits(raw_vec)
        p_write = sigmoid(w_logit)
        p_probe = sigmoid(g_logit)

        if self._stochastic:
            assert self._rng is not None
            action = 1 if self._rng.random() < p_write else 0
            latched = bool(action == 1)
            self._episode_decisions.append(
                ValveDecision(
                    raw_features=tuple(raw_vec),
                    head_index=0,
                    action=action,
                    old_logit=float(w_logit),
                    old_prob=float(p_write),
                    old_log_prob=float(bernoulli_log_prob(w_logit, action)),
                    step_index=int(step_index),
                    line_index=int(line_index),
                )
            )
        else:
            latched = p_write >= self._threshold

        all_feats = {**intra, **cross_ac}
        return float(lh), float(p_write), bool(latched), float(p_probe), all_feats

    def score_step_lines(self, scored_lines: Sequence[ScoredTraceLine]) -> list[ScoredTraceLine]:
        """Attach `lh_score`, `gate_score` (`p_write`), `latched`, and 14-dim spectral features."""
        enriched: list[ScoredTraceLine] = []
        decision_indices: list[int | None] = []
        g_probs: list[float] = []
        for sl in scored_lines:
            pre_intra = (
                sl.spectral_features
                if sl.spectral_features is not None
                and all(k in sl.spectral_features for k in VALVE_INTRA_FEATURES if k != "lh")
                else None
            )
            dec_before = len(self._episode_decisions)
            lh, p_write, latched, p_probe, all_feats = self.score_line_with_tokens(
                sl.mean_nll,
                sl.token_nlls,
                truncated=sl.truncated,
                precomputed_intra=pre_intra,
                step_index=sl.step_index,
                line_index=sl.line_index,
            )
            dec_idx = dec_before if len(self._episode_decisions) > dec_before else None
            decision_indices.append(dec_idx)
            g_probs.append(p_probe)
            enriched.append(
                ScoredTraceLine(
                    line_index=sl.line_index,
                    step_index=sl.step_index,
                    text=sl.text,
                    mean_nll=sl.mean_nll,
                    max_nll=sl.max_nll,
                    num_tokens=sl.num_tokens,
                    truncated=sl.truncated,
                    lh_score=lh,
                    latched=latched,
                    token_nlls=sl.token_nlls,
                    spectral_features=all_feats if all_feats else sl.spectral_features,
                    gate_score=p_write,
                )
            )

        # Stochastic rollout safety cap: keep top-p_write sampled lines per step only
        cap = self._max_latched_per_rollout
        if self._stochastic and cap is not None and cap > 0:
            latched_positions = [i for i, item in enumerate(enriched) if item.latched]
            if len(latched_positions) > cap:
                ranked = sorted(
                    latched_positions,
                    key=lambda idx: (-float(enriched[idx].gate_score or 0.0), idx),
                )
                keep_set = set(ranked[:cap])
                for idx in latched_positions:
                    if idx in keep_set:
                        continue
                    old_sl = enriched[idx]
                    enriched[idx] = ScoredTraceLine(
                        line_index=old_sl.line_index,
                        step_index=old_sl.step_index,
                        text=old_sl.text,
                        mean_nll=old_sl.mean_nll,
                        max_nll=old_sl.max_nll,
                        num_tokens=old_sl.num_tokens,
                        truncated=old_sl.truncated,
                        lh_score=old_sl.lh_score,
                        latched=False,
                        token_nlls=old_sl.token_nlls,
                        spectral_features=old_sl.spectral_features,
                        gate_score=old_sl.gate_score,
                    )
                    dec_idx = decision_indices[idx]
                    if dec_idx is not None:
                        old_dec = self._episode_decisions[dec_idx]
                        self._episode_decisions[dec_idx] = ValveDecision(
                            raw_features=old_dec.raw_features,
                            head_index=old_dec.head_index,
                            action=0,
                            old_logit=old_dec.old_logit,
                            old_prob=old_dec.old_prob,
                            old_log_prob=float(bernoulli_log_prob(old_dec.old_logit, 0)),
                            step_index=old_dec.step_index,
                            line_index=old_dec.line_index,
                        )

        self._last_step_g_probs = g_probs
        return enriched

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_type": "synaptic_valve_gate",
            "threshold": float(self._threshold),
            "eps": float(self.eps),
            "ema_alpha": float(self.ema_alpha),
            "window": int(self._window),
            "training_seeds": list(self._training_seeds),
            "unsupervised_scaler_seeds": list(self._scaler_seeds),
            "model": self._model,
            "protocol": self._protocol,
            "valve": self._valve.to_dict(),
            "positional_prior": self.prior.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        prior: PositionalPrior | None = None,
    ) -> SynapticValveGate:
        if prior is not None:
            resolved_prior = prior
        elif "positional_prior" in data and data["positional_prior"] is not None:
            resolved_prior = PositionalPrior.from_dict(data["positional_prior"])
        else:
            raise ValueError(
                "SynapticValveGate requires either embedded 'positional_prior' or explicit `prior`"
            )
        valve_data = data["valve"] if "valve" in data else data
        valve = TwoScaleSpectralSynapticValve.from_dict(valve_data)
        return cls(
            prior=resolved_prior,
            valve=valve,
            threshold=float(data.get("threshold", 0.5)),
            eps=float(data.get("eps", 0.50)),
            ema_alpha=float(data.get("ema_alpha", 0.20)),
            window=int(data.get("window", 8)),
            training_seeds=tuple(int(s) for s in data.get("training_seeds", ())),
            unsupervised_scaler_seeds=tuple(
                int(s) for s in data.get("unsupervised_scaler_seeds", ())
            ),
            model=str(data.get("model", "unknown")),
            protocol=str(data.get("protocol", "rlvr_grpo_synaptic_valve")),
        )

    def save_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(
        cls,
        path: Path | str,
        *,
        prior: PositionalPrior | None = None,
    ) -> SynapticValveGate:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw, prior=prior)


class LHopitalSynapticValveGate(LHopitalGate):
    """`lhopital_gym` streaming gate driven by `TwoScaleSpectralSynapticValve` (`g_logit`).

    Consumes ONLY observable `LHopitalObservation.cumulative_trace_lines` (`sub=drain`),
    maps them into the exact 14-dim unsupervised `VALVE_FEATURE_NAMES` vector, and uses
    head 2 (`p_probe = sigmoid(g_logit)`) to choose `EXTEND_LEASE` vs. `ADVANCE`.
    """

    def __init__(
        self,
        valve: TwoScaleSpectralSynapticValve,
        *,
        threshold: float = 0.5,
        window: int = 8,
        training_seeds: Collection[int] = (),
        name: str = "synaptic_valve_lhopital",
    ) -> None:
        if not (0.0 < float(threshold) < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        self._valve = valve
        self._threshold = float(threshold)
        self._window = int(window)
        self._training_seeds = tuple(sorted({int(s) for s in training_seeds}))
        self._name = str(name)
        self._extended = False
        self._stochastic = False
        self._rng: random.Random | None = None
        self._episode_decisions: list[ValveDecision] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def valve(self) -> TwoScaleSpectralSynapticValve:
        return self._valve

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def training_seeds(self) -> tuple[int, ...]:
        return self._training_seeds

    def set_stochastic(self, enabled: bool, rng: random.Random | None = None) -> None:
        self._stochastic = bool(enabled)
        self._rng = rng if rng is not None else (random.Random(0) if enabled else None)

    def consume_episode_decisions(self) -> list[ValveDecision]:
        decisions = list(self._episode_decisions)
        self._episode_decisions = []
        return decisions

    def reset(self) -> None:
        self._extended = False
        self._episode_decisions = []

    def select_action(self, observation: LHopitalObservation) -> tuple[LHopitalAction, str]:
        pts = parse_drain_points(observation.cumulative_trace_lines)
        if not pts:
            return LHopitalAction.ADVANCE, "awaiting initial drain point"

        _, cur_shards, _cur_ttl = pts[-1]
        if cur_shards == 0:
            return LHopitalAction.COMMIT, "pending_shards=0; commit"
        if observation.step_index >= observation.max_steps - 1:
            return LHopitalAction.COMMIT, "final step reached; commit"

        if not self._extended and len(pts) >= 2:
            feats = extract_lhopital_valve_features(pts, window=self._window)
            raw_vec = [
                sanitize_valve_feature_value(name, feats[name])
                for name in self._valve.feature_names
            ]
            _w_logit, _a_logit, g_logit = self._valve.forward_logits(raw_vec)
            p_probe = sigmoid(g_logit)

            if self._stochastic:
                assert self._rng is not None
                action = 1 if self._rng.random() < p_probe else 0
                self._episode_decisions.append(
                    ValveDecision(
                        raw_features=tuple(raw_vec),
                        head_index=2,
                        action=action,
                        old_logit=float(g_logit),
                        old_prob=float(p_probe),
                        old_log_prob=float(bernoulli_log_prob(g_logit, action)),
                        step_index=int(observation.step_index),
                        line_index=-1,
                    )
                )
                should_extend = bool(action == 1)
            else:
                should_extend = p_probe >= self._threshold

            if should_extend:
                self._extended = True
                return (
                    LHopitalAction.EXTEND_LEASE,
                    f"synaptic valve probe fired (p_probe={p_probe:.3f}, lh={feats['lh']:.2f})",
                )

        return LHopitalAction.ADVANCE, "synaptic valve advance"

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_type": "lhopital_synaptic_valve_gate",
            "name": self._name,
            "threshold": float(self._threshold),
            "window": int(self._window),
            "training_seeds": list(self._training_seeds),
            "valve": self._valve.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LHopitalSynapticValveGate:
        valve_data = data["valve"] if "valve" in data else data
        return cls(
            valve=TwoScaleSpectralSynapticValve.from_dict(valve_data),
            threshold=float(data.get("threshold", 0.5)),
            window=int(data.get("window", 8)),
            training_seeds=tuple(int(s) for s in data.get("training_seeds", ())),
            name=str(data.get("name", "synaptic_valve_lhopital")),
        )

    def save_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Path | str) -> LHopitalSynapticValveGate:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


__all__ = [
    "DEFAULT_VALVE_HIDDEN_DIMS",
    "DEFAULT_VALVE_INIT_BIAS",
    "LHopitalSynapticValveGate",
    "OUTPUT_HEAD_NAMES",
    "SynapticValveGate",
    "TwoScaleSpectralSynapticValve",
    "VALVE_CROSS_STEP_FEATURES",
    "VALVE_FEATURE_NAMES",
    "VALVE_INTRA_FEATURES",
    "ValveAdamW",
    "ValveDecision",
    "bernoulli_entropy",
    "bernoulli_entropy_grad",
    "bernoulli_log_prob",
    "build_valve_feature_vector",
    "extract_lhopital_valve_features",
    "sanitize_valve_feature_value",
    "sigmoid",
    "validate_valve_feature_names",
]
