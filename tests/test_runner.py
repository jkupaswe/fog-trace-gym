"""Unit & integration tests for fog_gym.runner backends, harness, and CLI.

Strictly self-contained: uses lightweight inline test policies with zero dependency
on `fog_gym.baselines`, `torch`, or `openai`.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

import pytest

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    ConfusionCell,
    EpisodeConfig,
    EpisodeRegime,
    FOG_ARCHETYPES,
    FogArchetype,
    ObservationArm,
    ObservationView,
    TraceEventKind,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.reward_and_gate import KeyValueWorkingMemory, ThresholdSurpriseGate
from fog_gym.runner import (
    AgentBackend,
    EpisodeScheduleItem,
    LocalPyTorchHook,
    OpenAIVLLMBackend,
    PyTorchStepContext,
    ScriptedBackend,
    build_balanced_schedule,
    format_observation_prompt,
    pack_run_archive,
    parse_action_response,
    run_ablation_suite,
    run_episode,
)


# ---------------------------------------------------------------------------
# Lightweight Self-Contained Test Policies (No fog_gym.baselines imports)
# ---------------------------------------------------------------------------


class _InlineNaivePolicy:
    """Minimal macro autopilot policy for testing ScriptedBackend & harness."""

    name = "inline_naive_macro"

    def __init__(self) -> None:
        self._stage = 0
        self.reset_calls = 0

    def reset(self) -> None:
        self._stage = 0
        self.reset_calls += 1

    def act(self, obs: ObservationView) -> AgentAction:
        if self._stage == 0:
            self._stage = 1
            return AgentAction(
                command=ActionCommand.STAGE_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                rationale="stage",
            )
        if self._stage == 1:
            self._stage = 2
            return AgentAction(
                command=ActionCommand.COMMIT_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                rationale="commit",
            )
        return AgentAction(
            command=ActionCommand.FINISH,
            horizon=ActionHorizon.MACRO_COMMIT,
            rationale="finish",
        )


class _InlineAdaptiveA4Policy:
    """Minimal self-contained A4 working-memory adaptive policy for suite tests."""

    name = "inline_adaptive_a4"

    def __init__(self) -> None:
        self._memory = KeyValueWorkingMemory()
        self._staged = False
        self._committed = False

    def reset(self) -> None:
        self._memory.reset()
        self._staged = False
        self._committed = False

    def act(self, obs: ObservationView) -> AgentAction:
        mem = self._memory.ingest(obs.structured_stream, obs.step_index)
        unresolved = set(mem["unresolved_kinds"])

        if obs.last_command == ActionCommand.PROBE_CONFIG:
            data = json.loads(obs.turn_snapshot)
            return AgentAction(
                command=ActionCommand.REMEDIATE,
                horizon=ActionHorizon.MICRO_PROBE,
                args={"target": "config", "override_flag": data["remediation_flag"]},
            )
        if obs.last_command == ActionCommand.PROBE_DIAGNOSTICS:
            data = json.loads(obs.turn_snapshot)
            return AgentAction(
                command=ActionCommand.REMEDIATE,
                horizon=ActionHorizon.MICRO_PROBE,
                args={
                    "target": "diagnostics",
                    "fault_key": data["fault_key"],
                    "remediation_code": data["remediation_code"],
                },
            )

        if TraceEventKind.CONFIG_SHADOWED.value in unresolved:
            return AgentAction(
                command=ActionCommand.PROBE_CONFIG,
                horizon=ActionHorizon.MICRO_PROBE,
            )
        if TraceEventKind.ERROR_MASKED.value in unresolved:
            return AgentAction(
                command=ActionCommand.PROBE_DIAGNOSTICS,
                horizon=ActionHorizon.MICRO_PROBE,
            )
        if TraceEventKind.LOCK_EPOCH.value in unresolved:
            return AgentAction(
                command=ActionCommand.PROBE_LOCK,
                horizon=ActionHorizon.MICRO_PROBE,
                args={"renew": True},
            )
        if TraceEventKind.WORKER_MUTATION.value in unresolved:
            self._staged = False
            return AgentAction(
                command=ActionCommand.PROBE_WORKER,
                horizon=ActionHorizon.MICRO_PROBE,
                args={"sync": True},
            )

        if not self._staged:
            self._staged = True
            return AgentAction(
                command=ActionCommand.STAGE_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
            )
        if not self._committed:
            self._committed = True
            return AgentAction(
                command=ActionCommand.COMMIT_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
            )
        return AgentAction(
            command=ActionCommand.FINISH,
            horizon=ActionHorizon.MACRO_COMMIT,
        )


def _callable_macro_policy(obs: ObservationView) -> AgentAction:
    if obs.last_command is None:
        return AgentAction(
            command=ActionCommand.STAGE_RELEASE,
            horizon=ActionHorizon.MACRO_COMMIT,
            rationale="stage",
        )
    if obs.last_command == ActionCommand.STAGE_RELEASE:
        return AgentAction(
            command=ActionCommand.COMMIT_RELEASE,
            horizon=ActionHorizon.MACRO_COMMIT,
            rationale="commit",
        )
    return AgentAction(
        command=ActionCommand.FINISH,
        horizon=ActionHorizon.MACRO_COMMIT,
        rationale="finish",
    )


# ---------------------------------------------------------------------------
# 1. Balanced Schedule Tests
# ---------------------------------------------------------------------------


def test_build_balanced_schedule_200_episodes_exact_2x2_balance() -> None:
    configs = build_balanced_schedule(
        num_episodes=200,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        arm=ObservationArm.A4_STRUCTURED_STREAM,
        seed_start=10,
        max_steps=12,
        skill_staleness_rate=0.25,
    )

    assert len(configs) == 200
    assert [cfg.seed for cfg in configs] == list(range(10, 210))
    assert all(cfg.arm == ObservationArm.A4_STRUCTURED_STREAM for cfg in configs)
    assert all(cfg.max_steps == 12 for cfg in configs)
    assert all(cfg.skill_staleness_rate == 0.25 for cfg in configs)

    clear_cfgs = [cfg for cfg in configs if cfg.regime == EpisodeRegime.CLEAR]
    foggy_cfgs = [cfg for cfg in configs if cfg.regime == EpisodeRegime.FOGGY]

    assert len(clear_cfgs) == 100
    assert len(foggy_cfgs) == 100
    assert all(cfg.archetype == FogArchetype.NONE for cfg in clear_cfgs)

    # All 4 fog archetypes evenly balanced: exact 25 each
    arch_counts = Counter(cfg.archetype for cfg in foggy_cfgs)
    assert set(arch_counts.keys()) == set(FOG_ARCHETYPES)
    assert all(count == 25 for count in arch_counts.values())

    # Balanced across SNR {0.50, 0.80, 0.95}: overall, within Foggy, within Clear, and per (arch, snr)
    foggy_snr = Counter(cfg.snr_noise_ratio for cfg in foggy_cfgs)
    clear_snr = Counter(cfg.snr_noise_ratio for cfg in clear_cfgs)
    overall_snr = Counter(cfg.snr_noise_ratio for cfg in configs)

    assert set(foggy_snr.keys()) == {0.50, 0.80, 0.95}
    assert set(clear_snr.keys()) == {0.50, 0.80, 0.95}
    assert max(foggy_snr.values()) - min(foggy_snr.values()) <= 1
    assert max(clear_snr.values()) - min(clear_snr.values()) <= 1
    assert max(overall_snr.values()) - min(overall_snr.values()) <= 1

    cell_counts = Counter((cfg.archetype, cfg.snr_noise_ratio) for cfg in foggy_cfgs)
    assert len(cell_counts) == 12
    assert max(cell_counts.values()) - min(cell_counts.values()) <= 1

    # Strict determinism & EpisodeScheduleItem round-trip
    configs_repeat = build_balanced_schedule(
        num_episodes=200,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        arm=ObservationArm.A4_STRUCTURED_STREAM,
        seed_start=10,
        max_steps=12,
        skill_staleness_rate=0.25,
    )
    assert configs == configs_repeat

    item = EpisodeScheduleItem.from_episode_config(configs[0])
    assert item.to_episode_config() == configs[0]
    assert item.to_dict()["seed"] == 10


@pytest.mark.parametrize("snr_levels", [(0.50, 0.80), (0.20, 0.50, 0.80, 0.95)])
def test_build_balanced_schedule_balances_even_snr_counts(snr_levels: tuple[float, ...]) -> None:
    configs = build_balanced_schedule(
        num_episodes=64,
        clear_ratio=0.5,
        snr_levels=snr_levels,
    )
    foggy_cfgs = [cfg for cfg in configs if cfg.regime == EpisodeRegime.FOGGY]
    assert len(foggy_cfgs) == 32
    cells = Counter((cfg.archetype, cfg.snr_noise_ratio) for cfg in foggy_cfgs)
    assert len(cells) == len(FOG_ARCHETYPES) * len(snr_levels)
    assert max(cells.values()) - min(cells.values()) <= 1


# ---------------------------------------------------------------------------
# 2. ScriptedBackend, Suite Persistence & Archive Packing Tests
# ---------------------------------------------------------------------------


def test_scripted_backend_wraps_policy_object_and_callable() -> None:
    policy_obj = _InlineNaivePolicy()
    backend_obj = ScriptedBackend(policy_obj)
    assert isinstance(backend_obj, AgentBackend)
    assert backend_obj.name == "inline_naive_macro"

    backend_fn = ScriptedBackend(_callable_macro_policy)
    assert backend_fn.name == "_callable_macro_policy"

    cfg = EpisodeConfig(
        seed=42,
        regime=EpisodeRegime.CLEAR,
        archetype=FogArchetype.NONE,
        snr_noise_ratio=0.80,
        arm=ObservationArm.A0_TURN_SNAPSHOT,
    )
    with FogRepoEnv() as env:
        traj_obj = run_episode(env, backend_obj, cfg)
        traj_fn = run_episode(env, backend_fn, cfg)

    assert policy_obj.reset_calls == 1
    assert traj_obj["episode_summary"]["passed"] is True
    assert traj_fn["episode_summary"]["passed"] is True
    assert traj_obj["episode_digest"] == traj_fn["episode_digest"]


@pytest.mark.parametrize("arm", list(ObservationArm))
def test_scripted_backend_run_ablation_suite_all_arms_and_archive(
    arm: ObservationArm,
    tmp_path: Path,
) -> None:
    configs = build_balanced_schedule(
        num_episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        arm=arm,
        seed_start=100,
        skill_staleness_rate=0.5 if arm == ObservationArm.A1_STATIC_SKILL else 0.0,
    )
    policy = _InlineAdaptiveA4Policy() if arm == ObservationArm.A4_STRUCTURED_STREAM else _InlineNaivePolicy()
    backend = ScriptedBackend(policy)

    run_dir = tmp_path / f"suite_{arm.value}"
    report = run_ablation_suite(
        backend=backend,
        configs=configs,
        output_dir=run_dir,
        pack_archive=True,
    )

    assert report["num_episodes"] == 8
    assert report["num_clear"] == 4
    assert report["num_foggy"] == 4
    assert report["arm"] == arm.value
    assert report["backend_name"] == backend.name
    assert report["elapsed_seconds"] >= 0.0
    assert report["episodes_per_second"] >= 0.0
    assert report["pass_rates"]["clear"] == 1.0

    if arm == ObservationArm.A4_STRUCTURED_STREAM:
        assert report["pass_rates"]["foggy"] == 1.0
        assert report["episode_confusion"]["tp"] == 4
        assert report["episode_confusion"]["tn"] == 4
        assert report["episode_confusion"]["fp"] == 0
        assert report["episode_confusion"]["fn"] == 0
    else:
        assert report["pass_rates"]["foggy"] == 0.0
        assert report["episode_confusion"]["fn"] == 4
        assert report["episode_confusion"]["tn"] == 4

    # Verify persisted files: trajectories.jsonl, summary.json, manifest.json
    traj_file = run_dir / "trajectories.jsonl"
    summary_file = run_dir / "summary.json"
    manifest_file = run_dir / "manifest.json"
    assert traj_file.is_file()
    assert summary_file.is_file()
    assert manifest_file.is_file()

    traj_lines = traj_file.read_text(encoding="utf-8").splitlines()
    assert len(traj_lines) == 8
    for line in traj_lines:
        row = json.loads(line)
        assert set(row.keys()) == {"episode_summary", "reset_events", "steps", "episode_digest"}

    summary_loaded = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary_loaded["num_episodes"] == 8
    assert summary_loaded["arm"] == arm.value
    assert "episode_confusion" in summary_loaded
    assert "elapsed_seconds" in summary_loaded

    expected_sha = (
        (Path(__file__).resolve().parents[1] / "CONTRACTS.sha256")
        .read_text(encoding="utf-8")
        .strip()
        .split()[0]
    )
    manifest_loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest_loaded["backend_name"] == backend.name
    assert manifest_loaded["arm"] == arm.value
    assert manifest_loaded["num_episodes"] == 8
    assert manifest_loaded["contracts_sha256"] == expected_sha

    # Verify archive path, deterministic member order, and byte-exact extraction integrity
    archive_path = Path(report["archive_path"])
    assert archive_path.is_file()
    assert archive_path == tmp_path / f"suite_{arm.value}.tar.gz"

    with tarfile.open(archive_path, mode="r:gz") as tar:
        member_names = tar.getnames()
        assert member_names == sorted(member_names)
        assert member_names == ["manifest.json", "summary.json", "trajectories.jsonl"]

        extract_dir = tmp_path / f"extracted_{arm.value}"
        extract_dir.mkdir()
        tar.extractall(path=extract_dir, filter="data")

    for filename in ("manifest.json", "summary.json", "trajectories.jsonl"):
        assert (extract_dir / filename).read_bytes() == (run_dir / filename).read_bytes()

    # Re-packing produces byte-identical tar.gz
    second_archive = pack_run_archive(run_dir, output_tar_gz=tmp_path / f"second_{arm.value}.tar.gz")
    assert second_archive.read_bytes() == archive_path.read_bytes()


# ---------------------------------------------------------------------------
# 3. OpenAIVLLMBackend Tests (Mocked Transport, Entropy, Memory & Gate)
# ---------------------------------------------------------------------------


def test_openai_vllm_backend_payload_entropy_memory_gate_and_parsing() -> None:
    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    # Exact probability distributions for deterministic Shannon entropy verification:
    # Token 1: [0.5, 0.5] -> H1 = ln(2)
    # Token 2: [0.8, 0.2] -> H2 = -(0.8*ln(0.8) + 0.2*ln(0.2))
    h1 = math.log(2.0)
    h2 = -(0.8 * math.log(0.8) + 0.2 * math.log(0.2))
    expected_entropy = (h1 + h2) / 2.0

    responses = [
        # Step 0 response: fenced markdown JSON block with MACRO_COMMIT (will be contracted by gate!)
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": (
                            "Inspecting telemetry carefully.\n"
                            "```json\n"
                            '{"command": "stage_release", "horizon": "macro_commit", '
                            '"args": {}, "rationale": "attempting stage"}\n'
                            "```"
                        ),
                    },
                    "logprobs": {
                        "content": [
                            {
                                "token": "{",
                                "logprob": math.log(0.5),
                                "top_logprobs": [
                                    {"token": "{", "logprob": math.log(0.5)},
                                    {"token": "[", "logprob": math.log(0.5)},
                                ],
                            },
                            {
                                "token": "}",
                                "logprob": math.log(0.2),
                                "top_logprobs": [
                                    {"token": "}", "logprob": math.log(0.8)},
                                    {"token": ",", "logprob": math.log(0.2)},
                                ],
                            },
                        ]
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 22, "total_tokens": 142},
        },
        # Step 1 response: direct JSON with thinking prefix
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": (
                            "<think>Config is shadowed, need probe_config.</think>\n"
                            '{"command": "probe_config", "horizon": "micro_probe", '
                            '"args": {}, "rationale": "diagnose shadow override"}'
                        ),
                    },
                    "logprobs": {
                        "content": [
                            {
                                "token": "ok",
                                "logprob": -0.05,
                                "top_logprobs": [
                                    {"token": "ok", "logprob": math.log(0.95)},
                                    {"token": "no", "logprob": math.log(0.05)},
                                ],
                            }
                        ]
                    },
                }
            ],
            "usage": {"total_tokens": 88},
        },
        # Step 2 response: malformed output -> clean error recovery
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Sorry, I forgot how to format JSON!",
                    },
                    "logprobs": {"content": []},
                }
            ],
            "usage": {"total_tokens": 30},
        },
    ]

    def _mock_transport(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        captured_requests.append((url, headers, payload))
        return responses[len(captured_requests) - 1]

    wm = KeyValueWorkingMemory()
    gate = ThresholdSurpriseGate(threshold=0.50)

    backend = OpenAIVLLMBackend(
        base_url="http://127.0.0.1:8000",
        model="Qwen/Qwen3-8B",
        api_key="test-key",
        temperature=0.0,
        max_tokens=192,
        top_logprobs=5,
        working_memory=wm,
        surprise_gate=gate,
        transport=_mock_transport,
    )
    assert backend.endpoint_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert backend.name == "vllm:Qwen/Qwen3-8B"

    with FogRepoEnv() as env:
        obs0 = env.reset(
            seed=55,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.80,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        backend.reset()

        # Call 1: Foggy A4 observation -> CONFIG_SHADOWED ingested into working memory
        action0 = backend.select_action(obs0)

        assert len(captured_requests) == 1
        req_url, req_headers, req_payload = captured_requests[0]
        assert req_url == "http://127.0.0.1:8000/v1/chat/completions"
        assert req_headers["Content-Type"] == "application/json"
        assert req_headers["Authorization"] == "Bearer test-key"
        assert req_payload["model"] == "Qwen/Qwen3-8B"
        assert req_payload["logprobs"] is True
        assert req_payload["top_logprobs"] == 5
        assert req_payload["temperature"] == 0.0
        assert req_payload["max_tokens"] == 192
        assert "[STRUCTURED_STREAM]" in req_payload["messages"][1]["content"]
        assert "[WORKING_MEMORY]" in req_payload["messages"][1]["content"]
        assert "CONFIG_SHADOWED" in req_payload["messages"][1]["content"]

        # Exact logprobs_summary + Shannon entropy + estimated_tokens
        assert action0.command == ActionCommand.STAGE_RELEASE
        assert action0.estimated_tokens == 142
        assert action0.logprobs_summary is not None
        assert action0.logprobs_summary["mean_logprob"] == pytest.approx(
            (math.log(0.5) + math.log(0.2)) / 2.0, rel=1e-9
        )
        assert action0.logprobs_summary["min_logprob"] == pytest.approx(math.log(0.2), rel=1e-9)
        assert action0.logprobs_summary["entropy"] == pytest.approx(expected_entropy, rel=1e-9)
        assert action0.logprobs_summary["completion_tokens"] == 2.0

        # WorkingMemory saw CONFIG_SHADOWED -> SurpriseGate triggered & contracted horizon!
        assert action0.surprise_score is not None
        assert action0.surprise_score >= gate.threshold
        assert action0.horizon == ActionHorizon.MICRO_PROBE

        # Step env and run Call 2 (<think> + direct JSON)
        obs1, _, _, _ = env.step(action0, policy_name=backend.name)
        action1 = backend.select_action(obs1)
        assert action1.command == ActionCommand.PROBE_CONFIG
        assert action1.horizon == ActionHorizon.MICRO_PROBE
        assert action1.estimated_tokens == 88
        assert action1.rationale == "diagnose shadow override"

        # Step env and run Call 3 (malformed JSON -> clean fallback recovery)
        obs2, _, _, _ = env.step(action1, policy_name=backend.name)
        action2 = backend.select_action(obs2)
        assert action2.command == ActionCommand.INSPECT_STATUS
        assert "parse_error_fallback" in action2.rationale
        assert action2.estimated_tokens == 30


def test_format_observation_prompt_respects_all_arms() -> None:
    with FogRepoEnv() as env:
        env.reset(
            seed=77,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.80,
            skill_staleness_rate=0.5,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        p_a0 = format_observation_prompt(env.build_arm_view(ObservationArm.A0_TURN_SNAPSHOT))
        p_a1 = format_observation_prompt(env.build_arm_view(ObservationArm.A1_STATIC_SKILL))
        p_a2 = format_observation_prompt(env.build_arm_view(ObservationArm.A2_RAW_MICRO_TRACE))
        p_a3 = format_observation_prompt(env.build_arm_view(ObservationArm.A3_NAIVE_ENTROPY))
        p_a4 = format_observation_prompt(
            env.build_arm_view(ObservationArm.A4_STRUCTURED_STREAM),
            memory_summary="working_memory: 1 unresolved",
        )

    assert "[TURN_SNAPSHOT]" in p_a0
    assert "[STATIC_SKILL_DOC]" not in p_a0
    assert "[RAW_MICRO_TRACE]" not in p_a0
    assert "[STRUCTURED_STREAM]" not in p_a0

    assert "[STATIC_SKILL_DOC]" in p_a1
    assert "[RAW_MICRO_TRACE]" not in p_a1

    assert "[RAW_MICRO_TRACE]" in p_a2
    assert "[RAW_MICRO_TRACE]" in p_a3
    assert "[STRUCTURED_STREAM]" not in p_a2

    assert "[STRUCTURED_STREAM]" in p_a4
    assert "[WORKING_MEMORY]" in p_a4
    assert "working_memory: 1 unresolved" in p_a4


def test_parse_action_response_edge_cases() -> None:
    # Case-insensitive enum names and inferred default horizon
    a1 = parse_action_response('{"command": "PROBE_LOCK", "args": {"renew": true}}')
    assert a1.command == ActionCommand.PROBE_LOCK
    assert a1.horizon == ActionHorizon.MICRO_PROBE
    assert a1.args == {"renew": True}

    # Unavailable command falls back cleanly
    a2 = parse_action_response(
        '{"command": "nonexistent_cmd", "horizon": "macro_commit"}',
        available_commands=(ActionCommand.STAGE_RELEASE, ActionCommand.FINISH),
    )
    assert a2.command == ActionCommand.STAGE_RELEASE
    assert "parse_error_fallback" in a2.rationale


# ---------------------------------------------------------------------------
# 4. LocalPyTorchHook Tests (Zero torch Import!)
# ---------------------------------------------------------------------------


def test_local_pytorch_hook_captures_hidden_states_entropies_and_zero_torch() -> None:
    assert "torch" not in sys.modules

    hook_events: list[PyTorchStepContext] = []
    step_counter = 0

    def _mock_forward(prompt_text: str, ctx: dict[str, Any]) -> dict[str, Any]:
        nonlocal step_counter
        step_counter += 1
        assert "[TASK]" in prompt_text
        assert "observation" in ctx
        assert "memory_state" in ctx

        obs: ObservationView = ctx["observation"]
        unresolved = set(ctx.get("unresolved_kinds", ()))

        if obs.last_command == ActionCommand.PROBE_CONFIG:
            data = json.loads(obs.turn_snapshot)
            action: dict[str, Any] = {
                "command": "remediate",
                "horizon": "micro_probe",
                "args": {"target": "config", "override_flag": data["remediation_flag"]},
                "rationale": "apply config remediation",
            }
        elif TraceEventKind.CONFIG_SHADOWED.value in unresolved:
            action = {
                "command": "probe_config",
                "horizon": "macro_commit",  # Intentionally macro to test gate contraction
                "args": {},
                "rationale": "probe config",
            }
        elif obs.last_command in (None, ActionCommand.REMEDIATE):
            action = {"command": "stage_release", "horizon": "macro_commit", "args": {}}
        elif obs.last_command == ActionCommand.STAGE_RELEASE:
            action = {"command": "commit_release", "horizon": "macro_commit", "args": {}}
        else:
            action = {"command": "finish", "horizon": "macro_commit", "args": {}}

        return {
            "action": action,
            "hidden_state": [float(step_counter), 0.25, -0.5],
            "token_logprobs": [-0.20, -0.60, -0.40],
            "token_entropies": [0.30, 0.90, 0.60],
            "total_tokens": 75,
        }

    backend = LocalPyTorchHook(
        forward_fn=_mock_forward,
        working_memory=KeyValueWorkingMemory(),
        surprise_gate=ThresholdSurpriseGate(threshold=0.50),
        hidden_state_hook=hook_events.append,
        name="custom_pt_hook",
    )
    assert backend.name == "custom_pt_hook"

    cfg = EpisodeConfig(
        seed=88,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
        snr_noise_ratio=0.80,
        arm=ObservationArm.A4_STRUCTURED_STREAM,
    )
    with FogRepoEnv() as env:
        traj = run_episode(env, backend, cfg)

    assert "torch" not in sys.modules
    assert traj["episode_summary"]["passed"] is True
    assert traj["episode_summary"]["episode_confusion_cell"] == ConfusionCell.TP.value

    assert len(hook_events) == len(traj["steps"])
    assert len(backend.captured_contexts) == len(hook_events)
    assert backend.last_context == hook_events[-1]

    # Step 0 had CONFIG_SHADOWED -> SurpriseGate contracted macro_commit -> micro_probe
    first_ctx = hook_events[0]
    assert first_ctx.hidden_state == [1.0, 0.25, -0.5]
    assert first_ctx.token_logprobs == [-0.20, -0.60, -0.40]
    assert first_ctx.token_entropies == [0.30, 0.90, 0.60]
    assert first_ctx.logprobs_summary is not None
    assert first_ctx.logprobs_summary["mean_logprob"] == pytest.approx(-0.40, rel=1e-9)
    assert first_ctx.logprobs_summary["min_logprob"] == pytest.approx(-0.60, rel=1e-9)
    assert first_ctx.logprobs_summary["entropy"] == pytest.approx(0.60, rel=1e-9)
    assert first_ctx.surprise_score is not None
    assert first_ctx.surprise_score >= 0.50
    assert first_ctx.selected_horizon == ActionHorizon.MICRO_PROBE

    # Verify action logged in trajectory step carries logprobs_summary, surprise_score & tokens
    step0_action = traj["steps"][0]["action"]
    assert step0_action["estimated_tokens"] == 75
    assert step0_action["surprise_score"] == pytest.approx(first_ctx.surprise_score, rel=1e-9)
    assert step0_action["logprobs_summary"]["entropy"] == pytest.approx(0.60, rel=1e-9)
    assert step0_action["logprobs_summary"]["mean_logprob"] == pytest.approx(-0.40, rel=1e-9)
    assert step0_action["logprobs_summary"]["min_logprob"] == pytest.approx(-0.60, rel=1e-9)

    # Reset clears captured contexts
    backend.reset()
    assert backend.last_context is None
    assert backend.captured_contexts == ()
    assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# 5. CLI & Isolation Checks
# ---------------------------------------------------------------------------


def test_runner_module_isolation_no_torch_openai_or_baselines_imports() -> None:
    code = (
        "import sys; "
        "import fog_gym.runner; "
        "assert 'torch' not in sys.modules; "
        "assert 'openai' not in sys.modules; "
        "assert 'fog_gym.baselines' not in sys.modules; "
        "print('ISOLATION_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ISOLATION_OK" in proc.stdout


def test_run_ablation_cli_pytorch_hook_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "run_ablation.py"
    out_dir = tmp_path / "cli_run"

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--arm",
            "A4",
            "--backend",
            "pytorch_hook",
            "--episodes",
            "8",
            "--clear-ratio",
            "0.5",
            "--snr",
            "0.50,0.80,0.95",
            "--seed-start",
            "200",
            "--max-steps",
            "12",
            "--output-dir",
            str(out_dir),
            "--pack-archive",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert "fog-trace-gym Ablation Report" in proc.stdout
    assert "Pass Rate" in proc.stdout
    assert "2x2 Epistemic Calibration Confusion Matrix" in proc.stdout

    assert (out_dir / "trajectories.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (tmp_path / "cli_run.tar.gz").is_file()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_episodes"] == 8
    assert summary["pass_rates"]["overall"] == 1.0


def test_openai_vllm_backend_clear_episode_stays_macro_and_real_urllib_http() -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    received_bodies: list[dict[str, Any]] = []
    received_paths: list[str] = []
    scripted_cmds = [
        '{"command": "stage_release", "horizon": "macro_commit", "args": {}, "rationale": "stage"}',
        '{"command": "commit_release", "horizon": "macro_commit", "args": {}, "rationale": "commit"}',
        '{"command": "finish", "horizon": "macro_commit", "args": {}, "rationale": "finish"}',
    ]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            received_paths.append(self.path)
            received_bodies.append(body)

            idx = min(len(received_bodies) - 1, len(scripted_cmds) - 1)
            reply = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": scripted_cmds[idx]},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "{",
                                    "logprob": math.log(0.99),
                                    "top_logprobs": [
                                        {"token": "{", "logprob": math.log(0.99)},
                                        {"token": " ", "logprob": math.log(0.01)},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 14, "total_tokens": 64},
            }
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        gate = ThresholdSurpriseGate(threshold=0.50)
        backend = OpenAIVLLMBackend(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="Qwen/Qwen4-35B-A3B",
            api_key="EMPTY",
            top_logprobs=5,
            timeout_s=5.0,
            working_memory=KeyValueWorkingMemory(),
            surprise_gate=gate,
        )
        cfg = EpisodeConfig(
            seed=314,
            regime=EpisodeRegime.CLEAR,
            archetype=FogArchetype.NONE,
            snr_noise_ratio=0.95,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        with FogRepoEnv() as env:
            traj = run_episode(env, backend, cfg)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    assert len(received_bodies) == 3
    assert all(p == "/v1/chat/completions" for p in received_paths)
    assert all(b["logprobs"] is True and b["top_logprobs"] == 5 for b in received_bodies)

    summary = traj["episode_summary"]
    assert summary["passed"] is True
    assert summary["episode_confusion_cell"] == ConfusionCell.TN.value
    assert summary["micro_probe_steps"] == 0
    assert summary["total_tokens"] == 3 * 64
    for step in traj["steps"]:
        assert step["action"]["surprise_score"] < gate.threshold
        assert step["action"]["horizon"] == ActionHorizon.MACRO_COMMIT.value


def test_run_ablation_suite_pack_archive_requires_output_dir() -> None:
    backend = ScriptedBackend(_InlineNaivePolicy())
    configs = build_balanced_schedule(num_episodes=2)
    with pytest.raises(ValueError, match="pack_archive=True requires output_dir"):
        run_ablation_suite(backend=backend, configs=configs, output_dir=None, pack_archive=True)


def test_patch4_command_reference_is_neutral_and_documents_all_nine_commands() -> None:
    with FogRepoEnv() as env:
        obs_clear = env.reset(
            seed=404,
            regime=EpisodeRegime.CLEAR,
            archetype=FogArchetype.NONE,
            arm=ObservationArm.A0_TURN_SNAPSHOT,
        )
        obs_fog = env.reset(
            seed=404,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            arm=ObservationArm.A0_TURN_SNAPSHOT,
        )

    prompt_clear = format_observation_prompt(obs_clear)
    prompt_fog = format_observation_prompt(obs_fog)
    assert prompt_clear == prompt_fog
    assert "[COMMAND_REFERENCE]" in prompt_clear
    for cmd in ActionCommand:
        assert f"- {cmd.value}:" in prompt_clear
    lower = prompt_clear.lower()
    for forbidden in ("foggy", "archetype", "shadow_env", "when fog"):
        assert forbidden not in lower


def test_patch4_openrouter_multiturn_history_provider_routing_and_missing_logprobs(
    tmp_path: Path,
) -> None:
    captured_requests: list[dict[str, Any]] = []
    turn_counter = {"n": 0}

    def _mock_openrouter_transport(
        _url: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        captured_requests.append(json.loads(json.dumps(payload)))
        idx = turn_counter["n"]
        turn_counter["n"] += 1

        if idx == 0:
            content = '{"command":"probe_config","horizon":"micro_probe","args":{},"rationale":"check cfg"}'
        elif idx == 1:
            content = "not valid json at all {{{{"
        elif idx == 2:
            # Verify prior probe_config JSON snapshot is preserved in compact message history
            history_blob = "\n".join(m["content"] for m in payload["messages"][1:-1])
            assert "remediation_flag" in history_blob
            # Verify old RAW_MICRO_TRACE and COMMAND_REFERENCE blocks are NOT repeated in history
            assert "[RAW_MICRO_TRACE]" not in history_blob
            assert "[COMMAND_REFERENCE]" not in history_blob
            flag = None
            for m in payload["messages"][1:-1]:
                if m["role"] == "user" and "remediation_flag" in m["content"]:
                    snap = m["content"].split("[TURN_SNAPSHOT]\n", 1)[1]
                    flag = json.loads(snap)["remediation_flag"]
            assert flag is not None
            content = json.dumps(
                {
                    "command": "remediate",
                    "horizon": "micro_probe",
                    "args": {"target": "config", "override_flag": flag},
                    "rationale": "apply probed flag from history",
                }
            )
        elif idx == 3:
            content = '{"command":"stage_release","horizon":"macro_commit","args":{},"rationale":"stage"}'
        else:
            content = '{"command":"commit_release","horizon":"macro_commit","args":{"finalize":true},"rationale":"commit"}'

        return {
            "id": f"gen-or-{idx}",
            "model": "qwen/qwen3-32b",
            "provider": "DeepInfra",
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    # Explicitly omit "logprobs" key to prove graceful None handling
                }
            ],
            "usage": {
                "prompt_tokens": 120 + idx * 10,
                "completion_tokens": 25,
                "total_tokens": 145 + idx * 10,
            },
        }

    provider_routing = {"order": ["DeepInfra"], "allow_fallbacks": False}
    extra_body = {"reasoning": {"effort": "low"}}
    backend = OpenAIVLLMBackend(
        base_url="https://openrouter.ai/api/v1",
        model="qwen/qwen3-32b",
        api_key="or-test-key",
        provider=provider_routing,
        extra_body=extra_body,
        transport=_mock_openrouter_transport,
    )

    cfg = EpisodeConfig(
        seed=612,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
        snr_noise_ratio=0.80,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
    )
    out_dir = tmp_path / "or_run"
    report = run_ablation_suite(
        backend=backend,
        configs=[cfg],
        output_dir=out_dir,
    )

    assert report["pass_rates"]["overall"] == 1.0
    assert len(captured_requests) == 5

    for i, req in enumerate(captured_requests):
        assert req["provider"] == provider_routing
        assert req["reasoning"] == {"effort": "low"}
        assert len(req["messages"]) == 2 + 2 * i

    lines = (out_dir / "trajectories.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    traj = json.loads(lines[0])
    steps = traj["steps"]
    assert len(steps) == 5
    for idx, step in enumerate(steps):
        meta = step["backend_meta"]
        assert meta["provider"] == "DeepInfra"
        assert meta["logprobs_available"] is False
        assert step["action"]["logprobs_summary"] is None
        assert meta["usage"]["total_tokens"] == 145 + idx * 10
        assert step["step_tokens"] == 145 + idx * 10
        if idx == 1:
            assert meta["parse_error"] is True
            assert meta["parse_error_reason"] is not None
            assert meta["raw_content_preview"] is not None
        else:
            assert meta["parse_error"] is False

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    bs = summary["backend_stats"]
    assert bs["providers"] == {"DeepInfra": 5}
    assert bs["total_parse_errors"] == 1
    assert bs["steps_with_logprobs"] == 0
    assert bs["steps_logged"] == 5
    assert bs["api_usage_totals"]["total_tokens"] == sum(145 + i * 10 for i in range(5))


def test_patch4_cli_parses_provider_json_and_extra_body_json() -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_ablation.py"
    spec = importlib.util.spec_from_file_location("run_ablation_cli_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    parser = mod.build_arg_parser()
    parsed = parser.parse_args(
        [
            "--backend",
            "vllm",
            "--vllm-base-url",
            "https://openrouter.ai/api/v1",
            "--vllm-model",
            "qwen/qwen3-32b",
            "--provider-json",
            '{"order":["DeepInfra"],"allow_fallbacks":false}',
            "--extra-body-json",
            '{"reasoning":{"effort":"low"}}',
        ]
    )
    assert parsed.provider_json == {"order": ["DeepInfra"], "allow_fallbacks": False}
    assert parsed.extra_body_json == {"reasoning": {"effort": "low"}}
    assert parsed.vllm_max_tokens == 2048
    assert parsed.workers == 1
    backend = mod._build_vllm_backend(parsed, ObservationArm.A4_STRUCTURED_STREAM)
    assert isinstance(backend, OpenAIVLLMBackend)


def test_finish_reason_length_truncation_and_workers_parallel_determinism(
    tmp_path: Path,
) -> None:
    import importlib.util

    # 1. Verify finish_reason="length" is captured in backend_meta and rolled up in backend_stats
    turn = {"idx": 0}

    def truncating_transport(
        _url: str,
        _headers: dict[str, str],
        _payload: dict[str, Any],
    ) -> dict[str, Any]:
        idx = turn["idx"]
        turn["idx"] += 1
        if idx == 0:
            return {
                "provider": "PrimeIntellect",
                "model": "thinkingmachines/inkling-2-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": ""},
                        "logprobs": None,
                    }
                ],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 2048,
                    "total_tokens": 2548,
                    "completion_tokens_details": {"reasoning_tokens": 2048},
                },
            }
        cmds = [
            {"command": "stage_release", "horizon": "macro_commit", "args": {}, "rationale": "stage"},
            {"command": "commit_release", "horizon": "macro_commit", "args": {}, "rationale": "commit"},
            {"command": "finish", "horizon": "macro_commit", "args": {}, "rationale": "done"},
        ]
        choice_obj = cmds[min(idx - 1, len(cmds) - 1)]
        return {
            "provider": "PrimeIntellect",
            "model": "thinkingmachines/inkling-2-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(choice_obj)},
                    "logprobs": None,
                }
            ],
            "usage": {"prompt_tokens": 520, "completion_tokens": 48, "total_tokens": 568},
        }

    vllm_backend = OpenAIVLLMBackend(
        base_url="https://openrouter.ai/api/v1",
        model="thinkingmachines/inkling-2-mini",
        max_tokens=2048,
        transport=truncating_transport,
    )
    cfg = EpisodeConfig(
        seed=3001,
        regime=EpisodeRegime.CLEAR,
        archetype=FogArchetype.NONE,
        snr_noise_ratio=0.50,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        max_steps=8,
    )
    trunc_dir = tmp_path / "trunc_run"
    trunc_report = run_ablation_suite(
        backend=vllm_backend,
        configs=[cfg],
        output_dir=trunc_dir,
    )
    bs = trunc_report["backend_stats"]
    assert bs["total_parse_errors"] == 1
    assert bs["length_truncations"] == 1

    traj = json.loads((trunc_dir / "trajectories.jsonl").read_text(encoding="utf-8").strip())
    assert traj["steps"][0]["backend_meta"]["finish_reason"] == "length"
    assert traj["steps"][1]["backend_meta"]["finish_reason"] == "stop"

    # 2. Verify workers=4 preserves deterministic ordering and byte-identical trajectories.jsonl vs workers=1
    from fog_gym.baselines import make_baseline_policy

    configs = build_balanced_schedule(
        num_episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        arm=ObservationArm.A4_STRUCTURED_STREAM,
        seed_start=4000,
    )
    seq_dir = tmp_path / "seq_run"
    par_dir = tmp_path / "par_run"
    seq_report = run_ablation_suite(
        backend=ScriptedBackend(make_baseline_policy("oracle")),
        configs=configs,
        output_dir=seq_dir,
        workers=1,
    )
    par_report = run_ablation_suite(
        backend=ScriptedBackend(make_baseline_policy("oracle")),
        configs=configs,
        output_dir=par_dir,
        workers=4,
        backend_factory=lambda: ScriptedBackend(make_baseline_policy("oracle")),
    )

    assert (seq_dir / "trajectories.jsonl").read_text(encoding="utf-8") == (
        par_dir / "trajectories.jsonl"
    ).read_text(encoding="utf-8")
    assert seq_report["episode_confusion"] == par_report["episode_confusion"]
    assert seq_report["foggy_outcomes"] == par_report["foggy_outcomes"]
    assert par_report["foggy_outcomes"] == {
        "detected_and_passed": 4,
        "detected_but_failed": 0,
        "missed_and_failed": 0,
    }

    with pytest.raises(ValueError, match="backend_factory"):
        run_ablation_suite(
            backend=ScriptedBackend(make_baseline_policy("oracle")),
            configs=configs,
            workers=2,
        )

    # 3. Verify CLI accepts --workers 4 and defaults --vllm-max-tokens to 2048
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_ablation.py"
    spec = importlib.util.spec_from_file_location("run_ablation_workers_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parsed = mod.build_arg_parser().parse_args(["--workers", "4"])
    assert parsed.workers == 4
    assert parsed.vllm_max_tokens == 2048


def test_no_logprobs_omits_logprobs_keys_from_request_payload() -> None:
    import importlib.util

    captured_payloads: list[dict[str, Any]] = []

    def strict_no_logprobs_transport(
        _url: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        assert "logprobs" not in payload, f"Unexpected 'logprobs' key in payload: {payload}"
        assert "top_logprobs" not in payload, f"Unexpected 'top_logprobs' key in payload: {payload}"
        captured_payloads.append(dict(payload))
        return {
            "provider": "Anthropic",
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "command": "stage_release",
                                "horizon": "macro_commit",
                                "args": {},
                                "rationale": "stage without logprobs",
                            }
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 300, "completion_tokens": 32, "total_tokens": 332},
        }

    # 1. Direct OpenAIVLLMBackend(request_logprobs=False)
    backend = OpenAIVLLMBackend(
        base_url="https://openrouter.ai/api/v1",
        model="anthropic/claude-sonnet-4",
        request_logprobs=False,
        transport=strict_no_logprobs_transport,
    )
    assert backend.request_logprobs is False

    cfg = EpisodeConfig(
        seed=5001,
        regime=EpisodeRegime.CLEAR,
        archetype=FogArchetype.NONE,
        snr_noise_ratio=0.50,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        max_steps=6,
    )
    with FogRepoEnv() as env:
        obs = env.reset(config=cfg)
        action = backend.select_action(obs)

    assert len(captured_payloads) == 1
    assert "logprobs" not in captured_payloads[0]
    assert "top_logprobs" not in captured_payloads[0]
    assert action.command == ActionCommand.STAGE_RELEASE
    assert action.logprobs_summary is None
    meta = backend.get_last_step_metadata()
    assert meta is not None
    assert meta["logprobs_available"] is False

    # 2. CLI --no-logprobs flag wiring (and default False -> request_logprobs=True)
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_ablation.py"
    spec = importlib.util.spec_from_file_location("run_ablation_nologprobs_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    parser = mod.build_arg_parser()
    parsed_default = parser.parse_args(["--backend", "vllm"])
    assert parsed_default.no_logprobs is False
    assert mod._build_vllm_backend(parsed_default, ObservationArm.A2_RAW_MICRO_TRACE).request_logprobs is True

    parsed_flag = parser.parse_args(
        ["--backend", "vllm", "--vllm-model", "anthropic/claude-sonnet-4", "--no-logprobs"]
    )
    assert parsed_flag.no_logprobs is True
    cli_backend = mod._build_vllm_backend(parsed_flag, ObservationArm.A2_RAW_MICRO_TRACE)
    assert cli_backend.request_logprobs is False
    cli_backend._transport = strict_no_logprobs_transport
    with FogRepoEnv() as env:
        obs = env.reset(config=cfg)
        cli_action = cli_backend.select_action(obs)
    assert cli_action.logprobs_summary is None
    assert len(captured_payloads) == 2


def test_http_retry_backoff_429_retry_after_and_non_retryable_4xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import email.message
    import io
    import urllib.error

    from fog_gym.runner import backends as backends_mod

    ok_body = json.dumps(
        {
            "provider": "OpenAI",
            "model": "openai/gpt-6.2-sol",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "command": "stage_release",
                                "horizon": "macro_commit",
                                "args": {},
                                "rationale": "retry succeeded",
                            }
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
    ).encode("utf-8")

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _make_http_err(code: int, body: str, headers_dict: dict[str, str] | None = None) -> urllib.error.HTTPError:
        msg = email.message.Message()
        for k, v in (headers_dict or {}).items():
            msg[k] = v
        return urllib.error.HTTPError(
            url="https://openrouter.ai/api/v1/chat/completions",
            code=code,
            msg="err",
            hdrs=msg,
            fp=io.BytesIO(body.encode("utf-8")),
        )

    # 1. HTTP 429 with Retry-After -> sleeps exact Retry-After -> succeeds on 200 OK
    sleeps: list[float] = []
    attempts = {"n": 0}

    def fake_urlopen_429(_req: Any, timeout: float = 60.0) -> _FakeResp:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _make_http_err(429, '{"error":{"message":"rate limit"}}', {"Retry-After": "1.5"})
        if attempts["n"] == 2:
            raise _make_http_err(503, '{"error":{"message":"unavailable"}}')
        return _FakeResp(ok_body)

    monkeypatch.setattr(backends_mod.urllib.request, "urlopen", fake_urlopen_429)
    monkeypatch.setattr(backends_mod.time, "sleep", lambda s: sleeps.append(float(s)))

    backend = OpenAIVLLMBackend(
        base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-6.2-sol",
        request_logprobs=False,
        max_retries=4,
    )
    resp = backend._http_post_json(
        backend.endpoint_url,
        {"Content-Type": "application/json"},
        {"model": "openai/gpt-6.2-sol", "messages": []},
    )
    assert resp["provider"] == "OpenAI"
    assert attempts["n"] == 3
    assert len(sleeps) == 2
    assert sleeps[0] == pytest.approx(1.5)
    assert 2.0 <= sleeps[1] <= 2.5  # 2**1 + small jitter

    # 2. X-RateLimit-Reset (Unix ms in OpenRouter body metadata) honored
    delay_ms = backends_mod._compute_retry_delay_s(
        0,
        body_detail=json.dumps({"error": {"metadata": {"headers": {"X-RateLimit-Reset": "1700000012000"}}}}),
        now_ts=1700000000.0,
    )
    assert delay_ms == pytest.approx(12.0)

    # 3. Non-retryable 4xx (400, 401, 402, 404) fail immediately with ZERO retries
    for non_retry_code in (400, 401, 402, 404):
        sleeps.clear()
        calls = {"n": 0}

        def fake_urlopen_4xx(_req: Any, timeout: float = 60.0, _code: int = non_retry_code) -> _FakeResp:
            calls["n"] += 1
            raise _make_http_err(_code, f'{{"error":{{"code":{_code}}}}}')

        monkeypatch.setattr(backends_mod.urllib.request, "urlopen", fake_urlopen_4xx)
        with pytest.raises(RuntimeError, match=f"HTTP {non_retry_code}"):
            backend._http_post_json(
                backend.endpoint_url,
                {"Content-Type": "application/json"},
                {"model": "openai/gpt-6.2-sol", "messages": []},
            )
        assert calls["n"] == 1
        assert sleeps == []




