"""Integrated deterministic RL/evaluation environment for fog-trace-gym.

Wires together the four orthogonal Stage 1 subsystems:
- `fog_gym.world.ProceduralFogWorld` (isolated SQLite + filesystem simulation)
- `fog_gym.telemetry.MultiRateTraceEmitter` & `build_observation_view` (A0-A4 views)
- `fog_gym.verifier.ExternalStateVerifier` (ungameable SQLite + FS state grader)
- `fog_gym.metrics` (`reward_and_gate` & `summarize_episode`)

ISOLATION INVARIANT:
Agent-facing `ObservationView` objects returned by `reset()` and `step()` NEVER
contain hidden ground-truth state (`WorldGroundTruthSpec`, `EpisodeRegime`,
`FogArchetype`, database paths, or active fog flags).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    FogArchetype,
    MICRO_PROBE_COMMANDS,
    ObservationArm,
    ObservationView,
    StepRecord,
    TaskPrompt,
    TraceEvent,
    VerifierResult,
    WorldGroundTruthSpec,
)
from fog_gym.metrics.reward_and_gate import (
    DEFAULT_REWARD_WEIGHTS,
    FogProbeTracker,
    RewardWeights,
    classify_episode_confusion_cell,
    compute_step_reward,
    compute_terminal_reward,
)
from fog_gym.metrics.scorer import summarize_episode
from fog_gym.telemetry.emitter import MultiRateTraceEmitter
from fog_gym.telemetry.views import build_observation_view, build_static_skill_doc
from fog_gym.verifier.verifier import ExternalStateVerifier
from fog_gym.world.world import ProceduralFogWorld


def _estimate_deterministic_step_tokens(
    action: AgentAction,
    observation_before: ObservationView | None,
    stdout: str,
    stderr: str,
) -> int:
    """Compute deterministic fallback token count when a policy leaves estimated_tokens=0.

    If `action.estimated_tokens > 0` (e.g., reported by vLLM/PyTorch backends),
    that exact count is used verbatim.
    """
    if action.estimated_tokens > 0:
        return action.estimated_tokens

    action_chars = len(action.to_json())
    io_chars = len(stdout) + len(stderr)
    obs_chars = 0
    if observation_before is not None:
        obs_chars += len(observation_before.turn_snapshot)
        if observation_before.static_skill_doc is not None:
            obs_chars += len(observation_before.static_skill_doc)
        if observation_before.raw_micro_trace:
            obs_chars += sum(len(line) for line in observation_before.raw_micro_trace)
        if observation_before.structured_stream:
            obs_chars += sum(len(evt.to_json()) for evt in observation_before.structured_stream)

    return max(16, 24 + (action_chars + io_chars + obs_chars) // 4)


class FogRepoEnv:
    """Deterministic, procedurally randomized Foggy Proprietary Repo Gym environment."""

    def __init__(
        self,
        *,
        reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
        verifier: ExternalStateVerifier | None = None,
    ) -> None:
        self._reward_weights = reward_weights
        self._verifier = verifier or ExternalStateVerifier()
        self._probe_tracker = FogProbeTracker()

        self._config: EpisodeConfig | None = None
        self._world: ProceduralFogWorld | None = None
        self._emitter: MultiRateTraceEmitter | None = None
        self._task: TaskPrompt | None = None
        self._static_skill_doc: str | None = None

        self._last_observation: ObservationView | None = None
        self._reset_events: tuple[TraceEvent, ...] = ()
        self._step_records: list[StepRecord] = []
        self._verifier_result: VerifierResult | None = None
        self._done: bool = False
        self._last_state_digest: str = ""

    # ------------------------------------------------------------------
    # Lifecycle & Context Management
    # ------------------------------------------------------------------

    def __enter__(self) -> FogRepoEnv:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Cleanly close the active world and release any temporary workspace."""
        if self._world is not None:
            try:
                self._world.close()
            finally:
                self._world = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Core Gym API: reset() and step()
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: int = 0,
        regime: EpisodeRegime = EpisodeRegime.CLEAR,
        archetype: FogArchetype = FogArchetype.NONE,
        snr_noise_ratio: float = 0.80,
        *,
        arm: ObservationArm = ObservationArm.A4_STRUCTURED_STREAM,
        max_steps: int = 12,
        skill_staleness_rate: float = 0.0,
        mutation_tick: int | None = None,
        lock_ttl_ticks: int | None = None,
        config: EpisodeConfig | None = None,
    ) -> ObservationView:
        """Reset environment to a freshly seeded isolated episode.

        Accepts either explicit parameters `(seed, regime, archetype, snr_noise_ratio, ...)`
        or a pre-constructed `EpisodeConfig` via `config=...`.

        Returns a strictly agent-visible `ObservationView` with zero hidden ground truth.
        """
        # Always release any previous episode tempdir before allocating a new one
        self.close()

        if config is None:
            resolved_config = EpisodeConfig(
                seed=seed,
                regime=regime,
                archetype=archetype,
                snr_noise_ratio=snr_noise_ratio,
                max_steps=max_steps,
                skill_staleness_rate=skill_staleness_rate,
                arm=arm,
                mutation_tick=mutation_tick,
                lock_ttl_ticks=lock_ttl_ticks,
            )
        else:
            resolved_config = config

        self._config = resolved_config
        self._world = ProceduralFogWorld(resolved_config)
        self._emitter = MultiRateTraceEmitter(
            seed=resolved_config.seed,
            snr_noise_ratio=resolved_config.snr_noise_ratio,
        )
        self._step_records = []
        self._verifier_result = None
        self._done = False

        task, reset_outcome = self._world.reset()
        self._task = task
        self._last_state_digest = reset_outcome.state_digest
        self._probe_tracker.reset(fog_active_initial=reset_outcome.fog_active_after)

        # Build static SKILL.md once at episode start (never mutated mid-episode)
        self._static_skill_doc = build_static_skill_doc(
            base_skill_doc=self._world.skill_doc_initial,
            seed=resolved_config.seed,
            staleness_rate=resolved_config.skill_staleness_rate,
        )

        # Emit tick-0 telemetry stream with calibrated aleatoric noise
        self._reset_events = self._emitter.emit_step(
            causal_events=reset_outcome.causal_events,
            step_index=reset_outcome.step_index,
            logical_ts=reset_outcome.logical_ts,
        )

        obs = build_observation_view(
            arm=resolved_config.arm,
            step_index=0,
            max_steps=resolved_config.max_steps,
            task=task,
            last_command=None,
            last_exit_code=reset_outcome.exit_code,
            stdout=reset_outcome.stdout,
            stderr=reset_outcome.stderr,
            step_events=self._reset_events,
            cumulative_events=self._emitter.cumulative_events,
            static_skill_doc=self._static_skill_doc,
            done=reset_outcome.done,
        )
        self._last_observation = obs
        self._done = reset_outcome.done
        return obs

    def step(
        self,
        action: AgentAction,
        *,
        policy_name: str = "agent",
    ) -> tuple[ObservationView, float, bool, dict[str, Any]]:
        """Execute a single agent action, emit telemetry, score step, and verify on done.

        Returns `(observation_view, reward, done, info)`:
        - `observation_view`: strictly agent-visible `ObservationView` (never leaks ground truth).
        - `reward`: step reward, plus terminal reward when `done=True` so that
          `sum(rewards) == episode_summary.total_reward`.
        - `done`: True when the episode terminates (via `FINISH`, `finalize=True`, or `max_steps`).
        - `info`: audit dictionary containing `step_record`, and on termination
          `verifier_result`, `episode_summary`, and `episode_digest`.
        """
        if self._world is None or self._emitter is None or self._config is None or self._task is None:
            raise RuntimeError("FogRepoEnv.reset() must be called before step()")
        if self._done:
            raise RuntimeError("Episode has already terminated; call reset() to start a new episode")

        # Anti-reward-hacking enforcement: derive canonical horizon from actual command taxonomy
        # so an RL policy cannot disguise PROBE_* / REMEDIATE as MACRO_COMMIT to evade Clear FP
        # penalties, nor disguise macro commands as MICRO_PROBE to farm Foggy TP rewards.
        canonical_horizon = (
            ActionHorizon.MICRO_PROBE
            if action.command in MICRO_PROBE_COMMANDS
            else ActionHorizon.MACRO_COMMIT
        )
        if action.horizon != canonical_horizon:
            action = AgentAction(
                command=action.command,
                horizon=canonical_horizon,
                args=action.args,
                rationale=action.rationale,
                estimated_tokens=action.estimated_tokens,
                surprise_score=action.surprise_score,
                logprobs_summary=action.logprobs_summary,
            )

        obs_before = self._last_observation
        outcome = self._world.step(action)
        self._last_state_digest = outcome.state_digest

        step_events = self._emitter.emit_step(
            causal_events=outcome.causal_events,
            step_index=outcome.step_index,
            logical_ts=outcome.logical_ts,
        )
        causal_count = sum(1 for e in step_events if e.is_causal_kind)
        noise_count = len(step_events) - causal_count

        step_tokens = _estimate_deterministic_step_tokens(
            action=action,
            observation_before=obs_before,
            stdout=outcome.stdout,
            stderr=outcome.stderr,
        )

        is_duplicate_probe = self._probe_tracker.check_and_record(
            fog_active_before=outcome.fog_active_before,
            horizon=action.horizon,
            command=action.command,
            remediation_succeeded=outcome.remediation_succeeded,
        )
        confusion_cell, step_reward = compute_step_reward(
            fog_active_before=outcome.fog_active_before,
            horizon=action.horizon,
            step_tokens=step_tokens,
            remediation_succeeded=outcome.remediation_succeeded,
            is_duplicate_probe=is_duplicate_probe,
            weights=self._reward_weights,
        )
        self._probe_tracker.on_step_transition(
            fog_active_before=outcome.fog_active_before,
            fog_active_after=outcome.fog_active_after,
        )

        step_record = StepRecord(
            step_index=outcome.step_index,
            logical_ts=outcome.logical_ts,
            action=action,
            exit_code=outcome.exit_code,
            stdout=outcome.stdout,
            stderr=outcome.stderr,
            emitted_events=step_events,
            causal_event_count=causal_count,
            noise_event_count=noise_count,
            fog_active_before=outcome.fog_active_before,
            fog_active_after=outcome.fog_active_after,
            confusion_cell=confusion_cell,
            step_reward=step_reward,
            step_tokens=step_tokens,
            worker_mutated_this_step=outcome.worker_mutated_this_step,
            remediation_succeeded=outcome.remediation_succeeded,
        )
        self._step_records.append(step_record)
        self._done = outcome.done

        obs = build_observation_view(
            arm=self._config.arm,
            step_index=outcome.step_index,
            max_steps=self._config.max_steps,
            task=self._task,
            last_command=action.command,
            last_exit_code=outcome.exit_code,
            stdout=outcome.stdout,
            stderr=outcome.stderr,
            step_events=step_events,
            cumulative_events=self._emitter.cumulative_events,
            static_skill_doc=self._static_skill_doc,
            done=outcome.done,
        )
        self._last_observation = obs

        total_step_reward = step_reward
        info: dict[str, Any] = {
            "step_record": step_record,
            "state_digest": self._last_state_digest,
        }

        if outcome.done:
            verifier_result = self.verify()
            summary = self.summarize(policy_name=policy_name)
            episode_cell = classify_episode_confusion_cell(
                regime=self._config.regime,
                micro_probe_steps=summary.micro_probe_steps,
            )
            terminal_reward = compute_terminal_reward(
                verifier_result=verifier_result,
                episode_cell=episode_cell,
                weights=self._reward_weights,
            )
            total_step_reward = float(step_reward + terminal_reward)
            info["verifier_result"] = verifier_result
            info["episode_summary"] = summary
            info["episode_digest"] = self.get_episode_digest()

        return obs, total_step_reward, outcome.done, info

    # ------------------------------------------------------------------
    # Verification, Summaries & Audit Inspection (Harness / Evaluator Only)
    # ------------------------------------------------------------------

    def verify(self) -> VerifierResult:
        """Run independent read-only SQLite + filesystem verification against ground truth."""
        if self._world is None:
            raise RuntimeError("FogRepoEnv.reset() must be called before verify()")
        # Always verify against current workspace state (never reads agent stdout)
        result = self._verifier.verify(self._world.workspace_dir, self._world.spec)
        if self._done:
            self._verifier_result = result
        return result

    def summarize(self, policy_name: str = "agent") -> EpisodeSummary:
        """Build canonical `EpisodeSummary` for the current episode."""
        if self._world is None or self._config is None:
            raise RuntimeError("FogRepoEnv.reset() must be called before summarize()")
        vr = self._verifier_result if self._verifier_result is not None else self.verify()
        return summarize_episode(
            episode_id=self._world.spec.episode_id,
            config=self._config,
            policy_name=policy_name,
            steps=self._step_records,
            verifier_result=vr,
            state_digest=self.get_episode_digest(),
            weights=self._reward_weights,
        )

    def get_episode_digest(self) -> str:
        """Compute canonical SHA-256 digest over world state + full trace stream + steps."""
        if self._world is None or self._emitter is None:
            raise RuntimeError("FogRepoEnv.reset() must be called before get_episode_digest()")
        hasher = hashlib.sha256()
        hasher.update(f"WORLD:{self._last_state_digest}\n".encode("utf-8"))
        for evt in self._emitter.cumulative_events:
            hasher.update(evt.to_json().encode("utf-8"))
            hasher.update(b"\n")
        for rec in self._step_records:
            hasher.update(rec.to_json().encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def build_arm_view(self, arm: ObservationArm) -> ObservationView:
        """Project the current ground-truth step into any ablation arm view (A0-A4).

        Useful for controlled counterfactual comparisons on the exact same trajectory.
        """
        if (
            self._world is None
            or self._emitter is None
            or self._config is None
            or self._task is None
        ):
            raise RuntimeError("FogRepoEnv.reset() must be called before build_arm_view()")

        if self._step_records:
            last = self._step_records[-1]
            step_index = last.step_index
            last_cmd: ActionCommand | None = last.action.command
            last_exit = last.exit_code
            stdout = last.stdout
            stderr = last.stderr
            step_events = last.emitted_events
        else:
            step_index = 0
            last_cmd = None
            last_exit = 0
            stdout = "200 OK: workspace initialized"
            stderr = ""
            step_events = self._reset_events

        return build_observation_view(
            arm=arm,
            step_index=step_index,
            max_steps=self._config.max_steps,
            task=self._task,
            last_command=last_cmd,
            last_exit_code=last_exit,
            stdout=stdout,
            stderr=stderr,
            step_events=step_events,
            cumulative_events=self._emitter.cumulative_events,
            static_skill_doc=self._static_skill_doc,
            done=self._done,
        )

    @property
    def config(self) -> EpisodeConfig | None:
        return self._config

    @property
    def done(self) -> bool:
        return self._done

    @property
    def reset_events(self) -> tuple[TraceEvent, ...]:
        return self._reset_events

    def get_step_records(self) -> tuple[StepRecord, ...]:
        return tuple(self._step_records)

    def get_cumulative_trace(self) -> tuple[TraceEvent, ...]:
        if self._emitter is None:
            return ()
        return self._emitter.cumulative_events

    def get_ground_truth_spec(self) -> WorldGroundTruthSpec:
        """Internal harness accessor for hidden episode spec (NEVER pass to agents)."""
        if self._world is None:
            raise RuntimeError("FogRepoEnv.reset() must be called first")
        return self._world.spec

    def get_workspace_path_str(self) -> str:
        """Internal harness accessor for isolated tempdir path (NEVER pass to agents)."""
        if self._world is None:
            raise RuntimeError("FogRepoEnv.reset() must be called first")
        return str(self._world.workspace_dir)

    def export_trajectory_dict(self, policy_name: str = "agent") -> dict[str, Any]:
        """Serialize complete episode trajectory for compact JSONL logging."""
        summary = self.summarize(policy_name=policy_name)
        return {
            "episode_summary": summary.to_dict(),
            "reset_events": [e.to_dict() for e in self._reset_events],
            "steps": [s.to_dict() for s in self._step_records],
            "episode_digest": self.get_episode_digest(),
        }

    def export_trajectory_json(self, policy_name: str = "agent") -> str:
        """Canonical sorted-key JSON serialization of the full episode trajectory."""
        return json.dumps(
            self.export_trajectory_dict(policy_name=policy_name),
            sort_keys=True,
            separators=(",", ":"),
        )


__all__ = ["FogRepoEnv"]
