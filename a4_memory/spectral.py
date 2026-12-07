"""Two-scale spectral surprise features and disjoint-fit `SpectralLineGate` for Stage 2B-1.

Scale 1 — Intra-Line Token-NLL Spectrum (`extract_intra_line_spectral_features`):
  Separates semantic anomaly shocks from broadband random-hex UUID telemetry noise
  using strictly length-invariant spectral + waveform shape statistics.
  Explicitly EXCLUDES `log_num_tokens` and `peak_to_med_power` (zero length shortcuts).

Scale 2 — Cross-Step AC Stream Spectrum (`compute_cross_step_ac_spectrum`):
  Computes zero-mean AC `rfft` over a causal sliding window (`W=8`, zero-padded) of
  rate-of-change streams (`dx/dt`), separating monotonic drift (`coupled_drift_fog`)
  from broadband impulses (`precondition_spike_clear`) and Nyquist oscillations
  (`oscillating_burst_clear`).

Uses `numpy.fft.rfft` when NumPy is installed, with an exact pure-Python fallback.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

from a4_memory.sensor import (
    PositionalPrior,
    PriorSeededLHopitalGate,
    ScoredTraceLine,
)

try:  # pragma: no cover - environment-dependent fast path
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:
    _np = None

DEFAULT_SPECTRAL_FEATURES: tuple[str, ...] = (
    "lh",
    "std_nll",
    "high_nll_frac",
    "spec_entropy",
    "spec_flatness",
    "spec_centroid",
    "band_0_25",
    "band_25_50",
    "band_50_75",
    "band_75_100",
)

FORBIDDEN_LENGTH_SHORTCUT_FEATURES: frozenset[str] = frozenset(
    {
        "log_num_tokens",
        "num_tokens",
        "peak_to_med_power",
    }
)


def _rfft_power(
    vec: Sequence[float],
    *,
    drop_dc: bool = True,
    zero_mean: bool = True,
    floor: float = 1e-12,
) -> list[float]:
    """Compute exact real-FFT power spectrum `|rfft(x)|^2 + floor` (NumPy or pure Python)."""
    n = len(vec)
    if n == 0:
        return [floor]

    if _np is not None:  # pragma: no cover - covered when numpy present
        arr = _np.asarray(vec, dtype=_np.float64)
        if zero_mean:
            arr = arr - _np.mean(arr)
        spec = _np.fft.rfft(arr)
        power = (spec.real * spec.real + spec.imag * spec.imag) + floor
        if drop_dc:
            power = power[1:]
        if power.size == 0:
            return [floor]
        return [float(p) for p in power.tolist()]

    if zero_mean:
        mu = sum(vec) / n
        x = [float(v) - mu for v in vec]
    else:
        x = [float(v) for v in vec]

    n_bins = n // 2 + 1
    start_k = 1 if drop_dc else 0
    if start_k >= n_bins:
        return [floor]

    # Exact closed-form 8-point real FFT (matches general DFT / numpy.fft.rfft to <1e-14)
    if n == 8:
        x0, x1, x2, x3, x4, x5, x6, x7 = x
        s17 = x1 + x7
        d17 = x1 - x7
        s35 = x3 + x5
        d35 = x3 - x5
        s26 = x2 + x6
        d26 = x2 - x6
        c4 = 0.7071067811865475244
        re_diff = c4 * (s17 - s35)
        im_diff = c4 * (d17 + d35)
        re1 = (x0 - x4) + re_diff
        im1 = -d26 - im_diff
        re2 = (x0 + x4) - s26
        im2 = -x1 + x3 - x5 + x7
        re3 = (x0 - x4) - re_diff
        im3 = d26 - im_diff
        re4 = (x0 + x2 + x4 + x6) - (x1 + x3 + x5 + x7)
        powers_8 = [
            re1 * re1 + im1 * im1 + floor,
            re2 * re2 + im2 * im2 + floor,
            re3 * re3 + im3 * im3 + floor,
            re4 * re4 + floor,
        ]
        if not drop_dc:
            dc = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7
            return [dc * dc + floor, *powers_8]
        return powers_8

    powers: list[float] = []
    two_pi_over_n = -2.0 * math.pi / n
    for k in range(start_k, n_bins):
        re_s = 0.0
        im_s = 0.0
        ang_step = two_pi_over_n * k
        for idx, val in enumerate(x):
            ang = ang_step * idx
            re_s += val * math.cos(ang)
            im_s += val * math.sin(ang)
        powers.append(re_s * re_s + im_s * im_s + floor)
    return powers


def extract_intra_line_spectral_features(token_nlls: Sequence[float]) -> dict[str, float]:
    """Compute strictly length-invariant intra-line spectral & shape features from `token_nlls`.

    Returns:
      - `spec_flatness`: Wiener entropy `exp(mean(log P)) / mean(P)` on AC bins.
      - `spec_entropy`: Normalized Shannon entropy `-sum(p log p) / log(K)` in `[0, 1]`.
      - `spec_centroid`: Normalized Nyquist frequency centroid in `(0, 1]`.
      - `band_0_25`, `band_25_50`, `band_50_75`, `band_75_100`: Continuous proportional-overlap
        fractional band energies summing to `1.0` (invariant to token length `L`).
      - `std_nll`: Population standard deviation of token NLLs.
      - `high_nll_frac`: Fraction of tokens with `nll > mean + 1.5 * std`.

    Strictly EXCLUDES `log_num_tokens` and `peak_to_med_power` (no line-length shortcut).
    """
    v = [float(x) for x in token_nlls if math.isfinite(float(x))]
    n = len(v)
    if n == 0:
        return {
            "spec_flatness": 1.0,
            "spec_entropy": 1.0,
            "spec_centroid": 0.5,
            "band_0_25": 0.25,
            "band_25_50": 0.25,
            "band_50_75": 0.25,
            "band_75_100": 0.25,
            "std_nll": 0.0,
            "high_nll_frac": 0.0,
        }

    powers = _rfft_power(v, drop_dc=True, zero_mean=True, floor=1e-12)
    k_bins = len(powers)
    sum_p = sum(powers)
    mean_p = sum_p / k_bins
    probs = [p / sum_p for p in powers]

    spec_flatness = math.exp(sum(math.log(p) for p in powers) / k_bins) / mean_p
    if k_bins > 1:
        spec_entropy = -sum(pk * math.log(pk) for pk in probs if pk > 0.0) / math.log(k_bins)
    else:
        spec_entropy = 0.0
    spec_centroid = sum(((k + 1) / k_bins) * probs[k] for k in range(k_bins))

    bands = [0.0, 0.0, 0.0, 0.0]
    edges = (0.0, 0.25, 0.50, 0.75, 1.0)
    for k, pk in enumerate(probs):
        lo = k / k_bins
        hi = (k + 1) / k_bins
        width = hi - lo
        for b in range(4):
            ov = max(0.0, min(hi, edges[b + 1]) - max(lo, edges[b]))
            if ov > 0.0:
                bands[b] += pk * (ov / width)

    mu = sum(v) / n
    var = sum((x - mu) ** 2 for x in v) / n
    std_nll = math.sqrt(max(0.0, var))
    thr = mu + 1.5 * std_nll
    high_nll_frac = sum(1 for x in v if x > thr) / n

    return {
        "spec_flatness": float(spec_flatness),
        "spec_entropy": float(spec_entropy),
        "spec_centroid": float(spec_centroid),
        "band_0_25": float(bands[0]),
        "band_25_50": float(bands[1]),
        "band_50_75": float(bands[2]),
        "band_75_100": float(bands[3]),
        "std_nll": float(std_nll),
        "high_nll_frac": float(high_nll_frac),
    }


def compute_cross_step_ac_spectrum(
    rates: Sequence[float],
    *,
    window: int = 8,
) -> dict[str, float]:
    """Compute zero-mean AC `rfft` band ratios over a causal sliding window of `dx/dt`.

    Zero-means the last `min(len(rates), window)` observed samples, zero-pads to `window`,
    drops DC (`k=0`), and returns:
      - `ac_lf_ratio`: energy share in lowest 25% of Nyquist (`k=1` when `window=8`).
      - `ac_hf_ratio`: energy share in top 50% of Nyquist (`k=3..4` when `window=8`).
      - `ac_lf_hf_ratio`: `ac_lf_ratio / max(1e-12, ac_hf_ratio)`.
      - `ac_flatness`: Wiener spectral flatness across AC bins.
    """
    if window < 4 or window % 2 != 0:
        raise ValueError(f"window must be an even integer >= 4, got {window}")

    finite = [float(x) for x in rates if math.isfinite(float(x))]
    if len(finite) < 2:
        return {
            "ac_lf_ratio": 0.25,
            "ac_hf_ratio": 0.50,
            "ac_lf_hf_ratio": 0.50,
            "ac_flatness": 1.0,
        }

    w = finite[-window:]
    mu = sum(w) / len(w)
    w_centered_padded = [v - mu for v in w] + [0.0] * (window - len(w))
    powers = _rfft_power(w_centered_padded, drop_dc=True, zero_mean=False, floor=1e-12)
    k_bins = len(powers)  # window // 2 (4 bins for window=8: k=1,2,3,4)
    sum_p = sum(powers)
    mean_p = sum_p / k_bins

    lf_count = max(1, k_bins // 4)      # k=1 for window=8
    hf_start = k_bins // 2              # bins k=3,4 (indices 2,3) for window=8
    ac_lf_ratio = sum(powers[:lf_count]) / sum_p
    ac_hf_ratio = sum(powers[hf_start:]) / sum_p
    ac_lf_hf_ratio = ac_lf_ratio / max(1e-12, ac_hf_ratio)
    ac_flatness = math.exp(sum(math.log(p) for p in powers) / k_bins) / mean_p

    return {
        "ac_lf_ratio": float(ac_lf_ratio),
        "ac_hf_ratio": float(ac_hf_ratio),
        "ac_lf_hf_ratio": float(ac_lf_hf_ratio),
        "ac_flatness": float(ac_flatness),
    }


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense Newton systems."""
    n = len(b_vec)
    aug = [row[:] + [b_vec[i]] for i, row in enumerate(a_mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        inv_d = 1.0 / diag
        for j in range(col, n + 1):
            aug[col][j] *= inv_d
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _fit_standard_scaler(x_rows: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    n = len(x_rows)
    if n == 0:
        raise ValueError("Cannot fit standard scaler on empty dataset")
    d = len(x_rows[0])
    means = [sum(row[j] for row in x_rows) / n for j in range(d)]
    stds: list[float] = []
    for j in range(d):
        m = means[j]
        var = sum((row[j] - m) ** 2 for row in x_rows) / n
        sd = math.sqrt(max(0.0, var))
        stds.append(sd if sd > 1e-12 else 1.0)
    return means, stds


def _fit_l2_logreg_newton(
    x_rows: Sequence[Sequence[float]],
    y_labels: Sequence[int],
    *,
    c_reg: float = 1.0,
    max_iter: int = 40,
) -> tuple[list[float], float]:
    """Exact L2-regularized Logistic Regression (`class_weight='balanced'`) via Newton/IRLS."""
    n = len(x_rows)
    if n == 0 or len(y_labels) != n:
        raise ValueError("x_rows and y_labels must be non-empty and have matching lengths")
    d = len(x_rows[0])
    n_pos = sum(1 for yi in y_labels if int(yi) == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"SpectralLineGate fitting requires both positive and negative examples "
            f"(got pos={n_pos}, neg={n_neg})"
        )

    w_pos = n / (2.0 * n_pos)
    w_neg = n / (2.0 * n_neg)
    sw = [w_pos if int(yi) == 1 else w_neg for yi in y_labels]
    lam = 1.0 / float(c_reg)

    w = [0.0] * d
    b = 0.0

    def _loss(wv: list[float], bv: float) -> float:
        tot = 0.5 * lam * sum(wj * wj for wj in wv)
        for i in range(n):
            xi = x_rows[i]
            z = bv + sum(wv[j] * xi[j] for j in range(d))
            ys = 1.0 if int(y_labels[i]) == 1 else -1.0
            m = -ys * z
            if m > 30.0:
                tot += sw[i] * m
            elif m >= -30.0:
                tot += sw[i] * math.log1p(math.exp(m))
        return tot

    cur_loss = _loss(w, b)
    for _ in range(max_iter):
        grad = [lam * w[j] for j in range(d)] + [0.0]
        hess = [[0.0] * (d + 1) for _ in range(d + 1)]
        for j in range(d):
            hess[j][j] = lam + 1e-8
        hess[d][d] = 1e-8

        for i in range(n):
            xi = x_rows[i]
            z = b + sum(w[j] * xi[j] for j in range(d))
            if z >= 0.0:
                p = 1.0 / (1.0 + math.exp(-min(z, 40.0)))
            else:
                ez = math.exp(max(z, -40.0))
                p = ez / (1.0 + ez)
            diff = sw[i] * (p - int(y_labels[i]))
            r_wt = sw[i] * max(1e-9, p * (1.0 - p))
            for j in range(d):
                xj = xi[j]
                grad[j] += diff * xj
                rj = r_wt * xj
                hj = hess[j]
                for k in range(j, d):
                    hj[k] += rj * xi[k]
                hj[d] += rj
            grad[d] += diff
            hess[d][d] += r_wt

        for j in range(d + 1):
            for k in range(j + 1, d + 1):
                hess[k][j] = hess[j][k]

        if math.sqrt(sum(g * g for g in grad)) < 1e-8:
            break

        step = _solve_linear_system(hess, [-g for g in grad])
        alpha = 1.0
        improved = False
        for _ls in range(15):
            wn = [w[j] + alpha * step[j] for j in range(d)]
            bn = b + alpha * step[d]
            nl = _loss(wn, bn)
            if nl <= cur_loss + 1e-12:
                w, b, cur_loss = wn, bn, nl
                improved = True
                break
            alpha *= 0.5
        if not improved:
            break
    return w, b


class SpectralLineGate:
    """Strictly causal intra-line spectral surprise gate wrapping `PriorSeededLHopitalGate`.

    Scores each line strictly from `(lh, extract_intra_line_spectral_features(token_nlls))`
    using a standardized L2 logistic logit `z = bias + dot(weights, (x - means) / stds)`
    and latches when `z >= threshold` (default `0.0`).

    Never accesses `subsystem`, `step_index`, `archetype`, `regime`, `is_causal`,
    `is_distractor`, `text`, or forbidden line-length shortcuts (`log_num_tokens`,
    `peak_to_med_power`).
    """

    def __init__(
        self,
        *,
        prior: PositionalPrior,
        weights: Sequence[float],
        bias: float,
        means: Sequence[float],
        stds: Sequence[float],
        feature_names: Sequence[str] = DEFAULT_SPECTRAL_FEATURES,
        threshold: float = 0.0,
        eps: float = 0.50,
        ema_alpha: float = 0.20,
        training_seeds: Collection[int] = (),
        model: str = "unknown",
        protocol: str = "disjoint_spectral_lr",
    ) -> None:
        feat_tuple = tuple(str(f) for f in feature_names)
        forbidden = sorted(set(feat_tuple).intersection(FORBIDDEN_LENGTH_SHORTCUT_FEATURES))
        if forbidden:
            raise ValueError(
                f"SpectralLineGate forbids length-shortcut features: {forbidden}"
            )
        d = len(feat_tuple)
        if d == 0:
            raise ValueError("feature_names must be non-empty")
        if not (len(weights) == len(means) == len(stds) == d):
            raise ValueError(
                f"Dimension mismatch: feature_names={d}, weights={len(weights)}, "
                f"means={len(means)}, stds={len(stds)}"
            )
        if not math.isfinite(float(bias)) or not math.isfinite(float(threshold)):
            raise ValueError(f"bias and threshold must be finite, got bias={bias}, threshold={threshold}")

        clean_stds: list[float] = []
        for idx, sd in enumerate(stds):
            sv = float(sd)
            if not math.isfinite(sv) or sv <= 0.0:
                raise ValueError(f"std for feature {feat_tuple[idx]!r} must be finite and > 0, got {sv}")
            clean_stds.append(sv)

        self._feature_names = feat_tuple
        self._weights = tuple(float(v) for v in weights)
        self._bias = float(bias)
        self._means = tuple(float(v) for v in means)
        self._stds = tuple(clean_stds)
        self._threshold = float(threshold)
        self._training_seeds = tuple(sorted({int(s) for s in training_seeds}))
        self._model = str(model)
        self._protocol = str(protocol)
        self._lhopital_gate = PriorSeededLHopitalGate(
            prior=prior,
            eps=eps,
            ema_alpha=ema_alpha,
            threshold=1.65,
        )

    @property
    def prior(self) -> PositionalPrior:
        return self._lhopital_gate.prior

    @property
    def lhopital_gate(self) -> PriorSeededLHopitalGate:
        return self._lhopital_gate

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    @property
    def weights(self) -> tuple[float, ...]:
        return self._weights

    @property
    def bias(self) -> float:
        return self._bias

    @property
    def means(self) -> tuple[float, ...]:
        return self._means

    @property
    def stds(self) -> tuple[float, ...]:
        return self._stds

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
    def training_seeds(self) -> tuple[int, ...]:
        return self._training_seeds

    @property
    def model(self) -> str:
        return self._model

    @property
    def protocol(self) -> str:
        return self._protocol

    def assert_disjoint_from(self, eval_seeds: Collection[int]) -> None:
        """Raise `ValueError` if any eval seed overlaps `training_seeds` or `prior.calibration_seeds`."""
        eval_set = {int(s) for s in eval_seeds}
        train_overlap = sorted(set(self._training_seeds).intersection(eval_set))
        if train_overlap:
            raise ValueError(
                f"Out-of-sample spectral gate violation: eval seeds {train_overlap} overlap "
                f"spectral training seeds ({len(self._training_seeds)} seeds)"
            )
        self._lhopital_gate.prior.assert_disjoint_from(eval_set)

    def reset(self, prior: PositionalPrior | None = None) -> None:
        """Reset episode-local causal state (optionally switching out-of-sample prior)."""
        self._lhopital_gate.reset(prior=prior)

    def _feature_vector(
        self,
        lh: float,
        spectral_feats: Mapping[str, float],
    ) -> list[float]:
        return [
            float(lh) if name == "lh" else float(spectral_feats[name])
            for name in self._feature_names
        ]

    def score_line_with_tokens(
        self,
        mean_nll: float,
        token_nlls: Sequence[float],
        *,
        truncated: bool = False,
        precomputed_features: Mapping[str, float] | None = None,
    ) -> tuple[float, float, bool]:
        """Score a single trace line strictly causally, returning `(lh, logit_z, latched)`."""
        lh, _lh_latched = self._lhopital_gate.score_line(mean_nll, truncated=truncated)
        if truncated or not math.isfinite(float(mean_nll)):
            return 0.0, float("-inf"), False

        feats = (
            precomputed_features
            if precomputed_features is not None
            else extract_intra_line_spectral_features(token_nlls)
        )
        vec = self._feature_vector(lh, feats)
        z = self._bias + sum(
            self._weights[j] * ((vec[j] - self._means[j]) / self._stds[j])
            for j in range(len(self._feature_names))
        )
        latched = z >= self._threshold
        return float(lh), float(z), bool(latched)

    def score_step_lines(self, scored_lines: Sequence[ScoredTraceLine]) -> list[ScoredTraceLine]:
        """Attach `lh_score`, `gate_score` (spectral logit), and `latched` to step lines."""
        enriched: list[ScoredTraceLine] = []
        for sl in scored_lines:
            feats = (
                dict(sl.spectral_features)
                if sl.spectral_features is not None
                else extract_intra_line_spectral_features(sl.token_nlls)
            )
            lh, z, latched = self.score_line_with_tokens(
                sl.mean_nll,
                sl.token_nlls,
                truncated=sl.truncated,
                precomputed_features=feats,
            )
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
                    spectral_features=feats,
                    gate_score=z if math.isfinite(z) else -1e9,
                )
            )
        return enriched

    @classmethod
    def fit_disjoint(
        cls,
        episodes: Sequence[Mapping[str, Any]],
        *,
        prior: PositionalPrior | None = None,
        feature_names: Sequence[str] = DEFAULT_SPECTRAL_FEATURES,
        c_reg: float = 1.0,
        threshold: float = 0.0,
        eps: float = 0.50,
        ema_alpha: float = 0.20,
        eval_seeds_for_disjoint_check: Collection[int] = (),
        model: str = "unknown",
        protocol: str = "disjoint_spectral_lr",
    ) -> SpectralLineGate:
        """Fit `SpectralLineGate` strictly on disjoint training episodes.

        Each episode dict must contain:
          - `seed`: int
          - `lines`: sequence of dicts with `mean_nll`, `token_nlls`, `truncated` (optional),
            and `is_causal` (bool). Only the 1st-onset causal line per Foggy episode is
            labeled `y=1`; repeat causal lines (which suffer induction collapse) are skipped;
            all non-causal lines are labeled `y=0`.

        If `prior` is provided, it is used directly (and checked disjoint from eval seeds).
        If `prior` is `None`, an unsupervised `PositionalPrior` is fit across the training
        episodes using inner-LOO for training `lh` scores so training features have zero
        in-sample optimism.
        """
        if not episodes:
            raise ValueError("Cannot fit SpectralLineGate on empty episodes")

        feat_tuple = tuple(str(f) for f in feature_names)
        forbidden = sorted(set(feat_tuple).intersection(FORBIDDEN_LENGTH_SHORTCUT_FEATURES))
        if forbidden:
            raise ValueError(
                f"SpectralLineGate forbids length-shortcut features: {forbidden}"
            )

        train_seeds = sorted({int(ep["seed"]) for ep in episodes})
        eval_set = {int(s) for s in eval_seeds_for_disjoint_check}
        overlap = sorted(set(train_seeds).intersection(eval_set))
        if overlap:
            raise ValueError(
                f"Out-of-sample spectral gate violation: training seeds overlap eval seeds {overlap}"
            )
        if prior is not None:
            prior.assert_disjoint_from(eval_set)

        streams = [
            (
                int(ep["seed"]),
                [
                    (float(ln["mean_nll"]), bool(ln.get("truncated", False)))
                    for ln in ep.get("lines", ())
                ],
            )
            for ep in episodes
        ]

        if prior is None:
            fitted_prior = PositionalPrior.fit_unsupervised(
                streams,
                model=model,
                protocol=f"{protocol}_prior",
                eval_seeds_for_disjoint_check=eval_set,
            )
            use_inner_loo = len(episodes) >= 3
        else:
            fitted_prior = prior
            use_inner_loo = False

        x_rows: list[list[float]] = []
        y_labels: list[int] = []

        for ep_idx, ep in enumerate(episodes):
            ep_seed = int(ep["seed"])
            if use_inner_loo:
                cal_streams = [s for idx, s in enumerate(streams) if idx != ep_idx]
                ep_prior = PositionalPrior.fit_unsupervised(
                    cal_streams,
                    model=model,
                    protocol="inner_loo",
                    eval_seeds_for_disjoint_check=(ep_seed,),
                )
            else:
                ep_prior = fitted_prior

            lh_gate = PriorSeededLHopitalGate(
                ep_prior,
                eps=eps,
                ema_alpha=ema_alpha,
                threshold=1.65,
            )
            first_causal_seen = False
            for ln in ep.get("lines", ()):
                trunc = bool(ln.get("truncated", False))
                lh_val, _ = lh_gate.score_line(float(ln["mean_nll"]), truncated=trunc)
                is_c = bool(ln.get("is_causal", False))
                is_first_c = is_c and not first_causal_seen
                if is_c:
                    first_causal_seen = True
                if trunc or (is_c and not is_first_c):
                    continue
                feats = extract_intra_line_spectral_features(ln.get("token_nlls", ()))
                x_rows.append(
                    [lh_val if name == "lh" else float(feats[name]) for name in feat_tuple]
                )
                y_labels.append(1 if is_first_c else 0)

        means, stds = _fit_standard_scaler(x_rows)
        x_scaled = [
            [(row[j] - means[j]) / stds[j] for j in range(len(feat_tuple))]
            for row in x_rows
        ]
        weights, bias = _fit_l2_logreg_newton(x_scaled, y_labels, c_reg=c_reg)

        gate = cls(
            prior=fitted_prior,
            weights=weights,
            bias=bias,
            means=means,
            stds=stds,
            feature_names=feat_tuple,
            threshold=threshold,
            eps=eps,
            ema_alpha=ema_alpha,
            training_seeds=train_seeds,
            model=model,
            protocol=protocol,
        )
        gate.assert_disjoint_from(eval_set)
        return gate

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_type": "spectral_line_gate",
            "feature_names": list(self._feature_names),
            "weights": [float(v) for v in self._weights],
            "bias": float(self._bias),
            "means": [float(v) for v in self._means],
            "stds": [float(v) for v in self._stds],
            "threshold": float(self._threshold),
            "eps": float(self.eps),
            "ema_alpha": float(self.ema_alpha),
            "training_seeds": list(self._training_seeds),
            "model": self._model,
            "protocol": self._protocol,
            "positional_prior": self.prior.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        prior: PositionalPrior | None = None,
    ) -> SpectralLineGate:
        resolved_prior = (
            prior
            if prior is not None
            else PositionalPrior.from_dict(data["positional_prior"])
        )
        return cls(
            prior=resolved_prior,
            weights=[float(v) for v in data["weights"]],
            bias=float(data["bias"]),
            means=[float(v) for v in data["means"]],
            stds=[float(v) for v in data["stds"]],
            feature_names=tuple(str(f) for f in data["feature_names"]),
            threshold=float(data.get("threshold", 0.0)),
            eps=float(data.get("eps", 0.50)),
            ema_alpha=float(data.get("ema_alpha", 0.20)),
            training_seeds=tuple(int(s) for s in data.get("training_seeds", ())),
            model=str(data.get("model", "unknown")),
            protocol=str(data.get("protocol", "disjoint_spectral_lr")),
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
    ) -> SpectralLineGate:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw, prior=prior)


__all__ = [
    "DEFAULT_SPECTRAL_FEATURES",
    "FORBIDDEN_LENGTH_SHORTCUT_FEATURES",
    "SpectralLineGate",
    "compute_cross_step_ac_spectrum",
    "extract_intra_line_spectral_features",
]
