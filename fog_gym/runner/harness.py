"""Balanced evaluation harness, JSONL/manifest persistence, and archive packing.

Pure Python 3.12 standard library + `fog_gym.contracts` + `fog_gym.env` +
`fog_gym.metrics` + `fog_gym.runner.backends` (zero GPU or external dependencies).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import concurrent.futures
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import tarfile
import time
from typing import Any

from fog_gym.contracts import (
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    FOG_ARCHETYPES,
    FogArchetype,
    ObservationArm,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.reward_and_gate import DEFAULT_REWARD_WEIGHTS, RewardWeights
from fog_gym.metrics.scorer import aggregate_episode_summaries
from fog_gym.runner.backends import AgentBackend


@dataclass(frozen=True)
class EpisodeScheduleItem:
    """Typed schedule entry for constructing balanced 2x2 ablation sweeps."""

    seed: int
    regime: EpisodeRegime
    archetype: FogArchetype
    snr_noise_ratio: float
    arm: ObservationArm
    max_steps: int
    skill_staleness_rate: float

    def to_episode_config(self) -> EpisodeConfig:
        """Convert this schedule item into an immutable `EpisodeConfig`."""
        return EpisodeConfig(
            seed=self.seed,
            regime=self.regime,
            archetype=self.archetype,
            snr_noise_ratio=self.snr_noise_ratio,
            max_steps=self.max_steps,
            skill_staleness_rate=self.skill_staleness_rate,
            arm=self.arm,
        )

    @classmethod
    def from_episode_config(cls, config: EpisodeConfig) -> EpisodeScheduleItem:
        return cls(
            seed=config.seed,
            regime=config.regime,
            archetype=config.archetype,
            snr_noise_ratio=config.snr_noise_ratio,
            arm=config.arm,
            max_steps=config.max_steps,
            skill_staleness_rate=config.skill_staleness_rate,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "regime": self.regime.value,
            "archetype": self.archetype.value,
            "snr_noise_ratio": self.snr_noise_ratio,
            "arm": self.arm.value,
            "max_steps": self.max_steps,
            "skill_staleness_rate": self.skill_staleness_rate,
        }


def build_balanced_schedule(
    *,
    num_episodes: int = 200,
    clear_ratio: float = 0.5,
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    arm: ObservationArm = ObservationArm.A4_STRUCTURED_STREAM,
    seed_start: int = 0,
    max_steps: int = 12,
    skill_staleness_rate: float = 0.0,
) -> list[EpisodeConfig]:
    """Deterministically build a balanced 2x2 Clear/Foggy ablation schedule.

    Guarantees:
    - Exact `round(num_episodes * clear_ratio)` Clear episodes and remaining
      Foggy episodes.
    - Foggy episodes evenly distributed across all 4 `FOG_ARCHETYPES` (counts
      differ by at most 1) AND evenly distributed across all `snr_levels` and
      all `(archetype, snr)` cells (counts differ by at most 1).
    - Clear episodes evenly distributed across all `snr_levels` (and offset so
      overall SNR counts across Clear + Foggy also differ by at most 1).
    - Unique deterministic sequential seeds starting at `seed_start`.
    """
    if isinstance(num_episodes, bool) or num_episodes < 0:
        raise ValueError(f"num_episodes must be a non-negative int, got {num_episodes!r}")
    if isinstance(seed_start, bool) or not isinstance(seed_start, int):
        raise TypeError(f"seed_start must be an int, got {type(seed_start).__name__}")
    if not (0.0 <= clear_ratio <= 1.0):
        raise ValueError(f"clear_ratio must be in [0.0, 1.0], got {clear_ratio}")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if not (0.0 <= skill_staleness_rate <= 1.0):
        raise ValueError(
            f"skill_staleness_rate must be in [0.0, 1.0], got {skill_staleness_rate}"
        )

    snr_tuple = tuple(float(s) for s in snr_levels)
    if not snr_tuple:
        raise ValueError("snr_levels must contain at least one SNR noise ratio")
    for s in snr_tuple:
        if not (0.0 <= s < 1.0):
            raise ValueError(f"Each snr_level must be in [0.0, 1.0), got {s}")

    if num_episodes == 0:
        return []

    num_clear = round(num_episodes * clear_ratio)
    num_foggy = num_episodes - num_clear
    num_arch = len(FOG_ARCHETYPES)
    num_snr = len(snr_tuple)

    # Foggy assignments: Latin-shifted grid guarantees max-diff <= 1 across
    # archetypes, across SNR levels, AND across every (archetype, SNR) cell
    # regardless of gcd(num_arch, num_snr).
    foggy_specs: list[tuple[EpisodeRegime, FogArchetype, float]] = []
    foggy_snr_counts = [0] * num_snr
    for f_idx in range(num_foggy):
        arch_idx = f_idx % num_arch
        cycle = f_idx // num_arch
        snr_idx = (arch_idx + cycle) % num_snr
        foggy_snr_counts[snr_idx] += 1
        foggy_specs.append((EpisodeRegime.FOGGY, FOG_ARCHETYPES[arch_idx], snr_tuple[snr_idx]))

    # Clear assignments: balance across SNR levels while complementing any
    # foggy remainder so combined SNR totals also differ by at most 1.
    snr_order_for_clear = sorted(range(num_snr), key=lambda idx: (foggy_snr_counts[idx], idx))
    clear_specs: list[tuple[EpisodeRegime, FogArchetype, float]] = [
        (EpisodeRegime.CLEAR, FogArchetype.NONE, snr_tuple[snr_order_for_clear[c_idx % num_snr]])
        for c_idx in range(num_clear)
    ]

    # Deterministically interleave Clear and Foggy so prefixes remain balanced
    ordered_specs: list[tuple[EpisodeRegime, FogArchetype, float]] = []
    c_pos = 0
    f_pos = 0
    for _ in range(num_episodes):
        pick_clear = c_pos < num_clear and (
            f_pos >= num_foggy or (2 * c_pos + 1) * num_foggy <= (2 * f_pos + 1) * num_clear
        )
        if pick_clear:
            ordered_specs.append(clear_specs[c_pos])
            c_pos += 1
        else:
            ordered_specs.append(foggy_specs[f_pos])
            f_pos += 1

    configs: list[EpisodeConfig] = []
    for idx, (regime, archetype, snr) in enumerate(ordered_specs):
        item = EpisodeScheduleItem(
            seed=seed_start + idx,
            regime=regime,
            archetype=archetype,
            snr_noise_ratio=snr,
            arm=arm,
            max_steps=max_steps,
            skill_staleness_rate=skill_staleness_rate,
        )
        configs.append(item.to_episode_config())

    return configs


def run_episode(
    env: FogRepoEnv,
    backend: AgentBackend,
    config: EpisodeConfig,
) -> dict[str, Any]:
    """Execute one full episode and return its compact trajectory dictionary."""
    backend.reset()
    obs = env.reset(config=config)
    step_metadata: list[dict[str, Any] | None] = []

    while not obs.done:
        action = backend.select_action(obs)
        step_metadata.append(backend.get_last_step_metadata())
        obs, _reward, done, _info = env.step(action, policy_name=backend.name)
        if done:
            break

    traj = env.export_trajectory_dict(policy_name=backend.name)
    steps_list = traj.get("steps")
    if isinstance(steps_list, list):
        for step_dict, meta in zip(steps_list, step_metadata):
            if meta is not None and isinstance(step_dict, dict):
                step_dict["backend_meta"] = meta
    return traj


def _aggregate_backend_stats(trajectories: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Roll up OpenRouter/vLLM backend metadata (providers, API usage, parse errors, truncations)."""
    total_meta_steps = 0
    providers: dict[str, int] = {}
    parse_errors = 0
    length_truncations = 0
    steps_with_logprobs = 0
    api_prompt_tokens = 0
    api_completion_tokens = 0
    api_total_tokens = 0

    for traj in trajectories:
        for step in traj.get("steps", ()):
            if not isinstance(step, dict):
                continue
            meta = step.get("backend_meta")
            if not isinstance(meta, dict):
                continue
            total_meta_steps += 1
            provider = meta.get("provider")
            if provider is not None:
                key = str(provider)
                providers[key] = providers.get(key, 0) + 1
            if meta.get("parse_error"):
                parse_errors += 1
            if meta.get("finish_reason") == "length":
                length_truncations += 1
            if meta.get("logprobs_available"):
                steps_with_logprobs += 1
            usage = meta.get("usage")
            if isinstance(usage, dict):
                p_tok = int(usage.get("prompt_tokens") or 0)
                c_tok = int(usage.get("completion_tokens") or 0)
                t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
                api_prompt_tokens += max(0, p_tok)
                api_completion_tokens += max(0, c_tok)
                api_total_tokens += max(0, t_tok)

    if total_meta_steps == 0:
        return None

    return {
        "steps_logged": total_meta_steps,
        "providers": dict(sorted(providers.items())),
        "total_parse_errors": parse_errors,
        "parse_error_rate": parse_errors / total_meta_steps,
        "length_truncations": length_truncations,
        "steps_with_logprobs": steps_with_logprobs,
        "logprobs_rate": steps_with_logprobs / total_meta_steps,
        "api_usage_totals": {
            "prompt_tokens": api_prompt_tokens,
            "completion_tokens": api_completion_tokens,
            "total_tokens": api_total_tokens,
        },
    }


def _read_contracts_sha256() -> str | None:
    """Read frozen SHA-256 digest from `CONTRACTS.sha256` if present."""
    candidates = (
        Path(__file__).resolve().parents[2] / "CONTRACTS.sha256",
        Path.cwd() / "CONTRACTS.sha256",
    )
    for path in candidates:
        if path.is_file():
            raw = path.read_text(encoding="utf-8").strip()
            for line in raw.splitlines():
                stripped = line.strip()
                if stripped:
                    return stripped.split()[0]
    return None


def _normalize_tarinfo(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Zero volatile metadata for deterministic archive creation."""
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    return info


def pack_run_archive(
    run_dir: Path | str,
    output_tar_gz: Path | str | None = None,
) -> Path:
    """Deterministically pack all files under `run_dir` into a single `.tar.gz`.

    Files are archived using sorted POSIX relative paths with normalized tar/gzip
    metadata so archives are reproducible and ready for single-file Google Drive
    checkpointing on Colab.
    """
    run_path = Path(run_dir).resolve()
    if not run_path.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_path}")
    if not run_path.is_dir():
        raise NotADirectoryError(f"Run path is not a directory: {run_path}")

    archive_path = (
        Path(output_tar_gz)
        if output_tar_gz is not None
        else run_path.parent / f"{run_path.name}.tar.gz"
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_resolved = archive_path.resolve()

    files_to_pack = sorted(
        (
            p
            for p in run_path.rglob("*")
            if p.is_file() and p.resolve() != archive_resolved
        ),
        key=lambda p: p.relative_to(run_path).as_posix(),
    )

    with archive_path.open("wb") as raw_fp:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fp, mtime=0) as gz_fp:
            with tarfile.open(fileobj=gz_fp, mode="w") as tar:
                for file_path in files_to_pack:
                    rel_posix = file_path.relative_to(run_path).as_posix()
                    tar.add(file_path, arcname=rel_posix, filter=_normalize_tarinfo)

    return archive_path


def run_ablation_suite(
    *,
    backend: AgentBackend,
    configs: Sequence[EpisodeConfig],
    output_dir: Path | str | None = None,
    pack_archive: bool = False,
    reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
    workers: int = 1,
    backend_factory: Callable[[], AgentBackend] | None = None,
) -> dict[str, Any]:
    """Execute a full episode suite, aggregate 2x2 metrics, and persist artifacts.

    When `workers > 1`, executes episodes concurrently via `ThreadPoolExecutor`
    using an isolated `FogRepoEnv` and freshly constructed backend (from
    `backend_factory`) per episode while preserving deterministic `configs`
    ordering in trajectories and summary metrics.
    """
    if pack_archive and output_dir is None:
        raise ValueError("pack_archive=True requires output_dir to be provided")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if workers > 1 and backend_factory is None:
        raise ValueError(
            "workers > 1 requires backend_factory to construct isolated per-episode backends"
        )

    trajectories: list[dict[str, Any]] = []
    summaries: list[EpisodeSummary] = []

    t_start = time.perf_counter()
    if workers == 1 or len(configs) <= 1:
        with FogRepoEnv(reward_weights=reward_weights) as env:
            for cfg in configs:
                traj = run_episode(env, backend, cfg)
                trajectories.append(traj)
                summaries.append(EpisodeSummary.from_dict(traj["episode_summary"]))
    else:
        assert backend_factory is not None

        def _run_isolated(idx_cfg: tuple[int, EpisodeConfig]) -> tuple[int, dict[str, Any]]:
            idx, cfg = idx_cfg
            ep_backend = backend_factory()
            with FogRepoEnv(reward_weights=reward_weights) as env:
                return idx, run_episode(env, ep_backend, cfg)

        ordered: list[dict[str, Any] | None] = [None] * len(configs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, traj in pool.map(_run_isolated, enumerate(configs)):
                ordered[idx] = traj
        trajectories = [t for t in ordered if t is not None]
        summaries = [EpisodeSummary.from_dict(t["episode_summary"]) for t in trajectories]
    elapsed_seconds = max(0.0, time.perf_counter() - t_start)
    episodes_per_second = (len(configs) / elapsed_seconds) if elapsed_seconds > 0.0 else 0.0

    aggregated = aggregate_episode_summaries(summaries)
    backend_stats = _aggregate_backend_stats(trajectories)
    arms = sorted({cfg.arm.value for cfg in configs})
    arm_label: str | list[str] | None
    if len(arms) == 1:
        arm_label = arms[0]
    elif arms:
        arm_label = arms
    else:
        arm_label = None

    report: dict[str, Any] = {
        **aggregated,
        "backend_name": backend.name,
        "arm": arm_label,
        "arms": arms,
        "elapsed_seconds": elapsed_seconds,
        "episodes_per_second": episodes_per_second,
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "episodes_per_second": episodes_per_second,
        },
        "reward_weights": reward_weights.to_dict(),
    }
    if backend_stats is not None:
        report["backend_stats"] = backend_stats

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        trajectories_path = out_path / "trajectories.jsonl"
        with trajectories_path.open("w", encoding="utf-8") as fp:
            for traj in trajectories:
                fp.write(json.dumps(traj, sort_keys=True, separators=(",", ":")))
                fp.write("\n")

        summary_path = out_path / "summary.json"
        summary_path.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

        contracts_sha256 = _read_contracts_sha256()
        manifest: dict[str, Any] = {
            "backend_name": backend.name,
            "arm": arm_label,
            "arms": arms,
            "num_episodes": len(configs),
            "contracts_sha256": contracts_sha256,
            "elapsed_seconds": elapsed_seconds,
            "episodes_per_second": episodes_per_second,
            "files": [
                "manifest.json",
                "summary.json",
                "trajectories.jsonl",
            ],
            "reward_weights": reward_weights.to_dict(),
        }
        manifest_path = out_path / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

        report["output_dir"] = str(out_path)
        report["contracts_sha256"] = contracts_sha256

        if pack_archive:
            archive_path = pack_run_archive(out_path)
            report["archive_path"] = str(archive_path)

    return report


__all__ = [
    "EpisodeScheduleItem",
    "build_balanced_schedule",
    "pack_run_archive",
    "run_ablation_suite",
    "run_episode",
]
