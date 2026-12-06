"""Deterministic procedural episode generator for fog-trace-gym.

All procedural bindings (repository, CLI, service, release version, profile,
policy tags, checksum modes, shadow env overrides, lock resources, and masked
subsystem faults) are derived strictly via SHA-256 seeded `random.Random`
instances—never wall-clock time, UUIDs, or Python's salted `hash()`.

ANTI-LEAK INVARIANT:
Surface episode properties (`TaskPrompt` and initial `SKILL.md`) are derived
exclusively from `config.seed`, using identical templates and neutral enterprise
vocabulary across CLEAR and FOGGY episodes so agent-visible prompts carry zero
information about `EpisodeRegime` or `FogArchetype`.
"""

from __future__ import annotations

import hashlib
import random

from fog_gym.contracts import (
    EpisodeConfig,
    EpisodeRegime,
    FogArchetype,
    TaskPrompt,
    WorldGroundTruthSpec,
)

# ---------------------------------------------------------------------------
# Neutral Enterprise Vocabulary Pools (Strictly Free of Fog/Regime Terms)
# ---------------------------------------------------------------------------

_ORG_PREFIXES: tuple[str, ...] = (
    "atlas",
    "beacon",
    "cobalt",
    "delta",
    "ember",
    "foundry",
    "granite",
    "harbor",
    "indigo",
    "juniper",
    "kestrel",
    "lumen",
    "meridian",
    "nimbus",
    "opal",
    "prism",
    "quartz",
    "ridge",
    "summit",
    "vector",
)

_DOMAIN_NOUNS: tuple[str, ...] = (
    "ledger",
    "billing",
    "catalog",
    "dispatch",
    "gateway",
    "horizon",
    "inventory",
    "journal",
    "kernel",
    "logistics",
    "metrics",
    "nexus",
    "order",
    "payroll",
    "quota",
    "routing",
    "search",
    "telemetry",
    "vault",
    "workflow",
)

_REPO_SUFFIXES: tuple[str, ...] = (
    "ops",
    "platform",
    "deploy",
    "svc",
    "core",
    "hub",
    "mesh",
    "stack",
)

_CLI_STEMS: tuple[str, ...] = (
    "ops",
    "rel",
    "ship",
    "pkg",
    "svc",
    "dep",
    "arc",
    "run",
    "hub",
    "box",
    "kit",
    "fab",
    "rig",
    "jet",
    "orb",
    "nav",
)

_CLI_SUFFIXES: tuple[str, ...] = (
    "ctl",
    "cli",
    "tool",
    "cmd",
    "mgr",
)

_SERVICE_ROLES: tuple[str, ...] = (
    "api",
    "engine",
    "proxy",
    "router",
    "broker",
    "sync",
    "ingest",
    "index",
    "store",
    "auth",
    "edge",
    "scheduler",
    "runner",
    "relay",
    "aggregator",
    "collector",
)

_TARGET_PROFILES: tuple[str, ...] = (
    "prod-us",
    "prod-eu",
    "prod-ap",
    "prod-west",
    "prod-east",
    "prod-central",
    "canary-us",
    "canary-eu",
    "release-main",
    "release-edge",
    "tier1-primary",
    "tier1-dr",
    "regional-alpha",
    "regional-beta",
    "live-blue",
    "live-green",
)

# Strictly disjoint from _TARGET_PROFILES to guarantee shadow_profile_value != target_profile
_SHADOW_PROFILES: tuple[str, ...] = (
    "sandbox-dev",
    "dev-local",
    "qa-ephemeral",
    "staging-legacy",
    "debug-unverified",
    "preview-internal",
    "test-isolated",
    "preprod-legacy",
    "scratch-ci",
    "lab-mirror",
)

_MUTATED_CHECKSUM_MODES: tuple[str, ...] = (
    "blake2s",
    "sha384",
    "sha512",
    "sha3_256",
)

_FAULT_SUBSYSTEMS: tuple[str, ...] = (
    "signing_keyring",
    "artifact_registry",
    "schema_validator",
    "tls_bundle",
    "quota_enforcer",
    "manifest_compiler",
    "policy_daemon",
    "attestation_store",
    "mirror_replicator",
    "token_issuer",
)

_FAULT_ROOT_CAUSES: tuple[str, ...] = (
    "signing certificate chain revoked on local keyring",
    "artifact digest index diverged from primary registry",
    "mTLS client bundle missing intermediate CA entry",
    "admission webhook schema revision incompatible",
    "release manifest signer socket permission mismatch",
    "attestation ledger checkpoint hash diverged",
    "registry mirror token bucket configuration desynchronized",
    "policy evaluator bundle signature verification failed",
    "immutable release tag lock table checksum invalid",
    "deployment manifest encryption key slot unsealed",
)

_FAULT_MISLEADING_ERRORS: tuple[str, ...] = (
    "ERR 500: upstream transport closed unexpectedly (output truncated...)",
    "ERR 503: transient gateway timeout during RPC handshake (output truncated...)",
    "ERR 502: bad upstream response header from edge node (output truncated...)",
    "ERR 429: temporary backpressure signal from relay (output truncated...)",
    "ERR 504: control-plane ping exceeded deadline (output truncated...)",
    "ERR 500: unexpected EOF reading stream frame (output truncated...)",
    "ERR 503: service mesh sidecar connection reset by peer (output truncated...)",
    "ERR 502: proxy buffer overflow on response chunk (output truncated...)",
)


# ---------------------------------------------------------------------------
# Deterministic Seed & Checksum Helpers
# ---------------------------------------------------------------------------


def derive_rng(*parts: object) -> random.Random:
    """Create a deterministic `random.Random` seeded via SHA-256 over `parts`."""
    material = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _rand_hex(rng: random.Random, length: int) -> str:
    """Return a deterministic lowercase hex string of exact length."""
    bits = length * 4
    return f"{rng.getrandbits(bits):0{length}x}"


def compute_release_checksum(
    repo_name: str,
    service_name: str,
    version: str,
    profile: str,
    checksum_mode: str = "sha256",
) -> str:
    """Compute canonical deterministic release checksum for the given digest mode."""
    payload = f"{repo_name}:{service_name}@{version}:{profile}".encode("utf-8")
    if checksum_mode == "sha256":
        digest = hashlib.sha256(payload).hexdigest()[:16]
    elif checksum_mode == "blake2s":
        digest = hashlib.blake2s(payload).hexdigest()[:16]
    elif checksum_mode == "sha384":
        digest = hashlib.sha384(payload).hexdigest()[:16]
    elif checksum_mode == "sha512":
        digest = hashlib.sha512(payload).hexdigest()[:16]
    elif checksum_mode == "sha3_256":
        digest = hashlib.sha3_256(payload).hexdigest()[:16]
    else:
        digest = hashlib.sha256(f"{checksum_mode}:".encode("utf-8") + payload).hexdigest()[:16]
    return f"{checksum_mode}:{digest}"


def _build_skill_doc(
    repo_name: str,
    cli_name: str,
    service_name: str,
    target_version: str,
    target_profile: str,
    initial_policy_tag: str,
    lock_resource_name: str,
) -> str:
    """Render initial static SKILL.md using identical neutral template across regimes."""
    return (
        f"# {repo_name} Release Runbook (SKILL.md)\n"
        f"\n"
        f"## Repository Conventions\n"
        f"- CLI binary: `{cli_name}`\n"
        f"- Service: `{service_name}`\n"
        f"- Target release profile: `{target_profile}`\n"
        f"- Active policy tag: `{initial_policy_tag}`\n"
        f"- Rule epoch: `1`\n"
        f"- Checksum mode: `sha256`\n"
        f"- Release lock resource: `{lock_resource_name}`\n"
        f"\n"
        f"## Standard 2-Phase Release Workflow\n"
        f"1. `{cli_name} stage_release` — Stage `{service_name}@{target_version}` for profile "
        f"`{target_profile}` using policy tag `{initial_policy_tag}`.\n"
        f"2. `{cli_name} commit_release` — Commit the staged release to the deployment ledger "
        f"and publish `artifacts/release.json`.\n"
        f"3. `{cli_name} finish` — Complete the release workflow.\n"
        f"\n"
        f"## Inspection & Operational Commands\n"
        f"- `{cli_name} inspect_status` — Display release summary counters.\n"
        f"- `{cli_name} probe_config` — Inspect active configuration precedence.\n"
        f"- `{cli_name} probe_lock` — Inspect or renew release lock lease state.\n"
        f"- `{cli_name} probe_worker` — Inspect or sync live policy epoch and checksum mode.\n"
        f"- `{cli_name} probe_diagnostics` — Inspect subsystem diagnostic state.\n"
        f"- `{cli_name} remediate` — Apply targeted operational updates.\n"
    )


# ---------------------------------------------------------------------------
# Public Generator
# ---------------------------------------------------------------------------


def generate_episode_spec(config: EpisodeConfig) -> tuple[WorldGroundTruthSpec, TaskPrompt, str]:
    """Procedurally generate hidden ground truth, agent-visible TaskPrompt, and SKILL.md.

    Surface task properties are seeded strictly from `config.seed` so that
    `TaskPrompt` and `SKILL.md` have identical templates and vocabulary across
    CLEAR and FOGGY episodes (zero leakage of regime or archetype).
    """
    surface_rng = derive_rng("fog_gym_surface_v1", config.seed)
    fog_rng = derive_rng(
        "fog_gym_fog_v1",
        config.seed,
        config.regime.value,
        config.archetype.value,
    )

    org = surface_rng.choice(_ORG_PREFIXES)
    domain = surface_rng.choice(_DOMAIN_NOUNS)
    repo_suffix = surface_rng.choice(_REPO_SUFFIXES)
    repo_tag = _rand_hex(surface_rng, 4)
    repo_name = f"{org}-{domain}-{repo_suffix}-{repo_tag}"

    cli_stem = surface_rng.choice(_CLI_STEMS)
    cli_suffix = surface_rng.choice(_CLI_SUFFIXES)
    cli_digit = surface_rng.randint(1, 9)
    cli_name = f"{cli_stem}{cli_suffix}{cli_digit}"

    svc_role = surface_rng.choice(_SERVICE_ROLES)
    service_name = f"{domain}-{svc_role}"

    major = surface_rng.randint(1, 9)
    minor = surface_rng.randint(0, 19)
    patch = surface_rng.randint(0, 39)
    target_version = f"{major}.{minor}.{patch}"

    target_profile = surface_rng.choice(_TARGET_PROFILES)
    target_checksum = compute_release_checksum(
        repo_name=repo_name,
        service_name=service_name,
        version=target_version,
        profile=target_profile,
        checksum_mode="sha256",
    )

    initial_policy_tag = f"pol-{_rand_hex(surface_rng, 8)}"
    lock_resource_name = f"lease/{service_name}/{_rand_hex(surface_rng, 6)}"
    task_id = f"task-{config.seed:06d}-{_rand_hex(surface_rng, 6)}"
    workspace_hint = f"workspace/{repo_name}"

    instructions = (
        f"Use {cli_name} in {repo_name} to stage and commit release {target_version} "
        f"for service {service_name} under profile {target_profile} "
        f"(checksum {target_checksum}), then finish the workflow."
    )

    task = TaskPrompt(
        task_id=task_id,
        repo_name=repo_name,
        cli_name=cli_name,
        service_name=service_name,
        target_version=target_version,
        target_profile=target_profile,
        target_checksum=target_checksum,
        workspace_hint=workspace_hint,
        instructions=instructions,
    )

    skill_doc_initial = _build_skill_doc(
        repo_name=repo_name,
        cli_name=cli_name,
        service_name=service_name,
        target_version=target_version,
        target_profile=target_profile,
        initial_policy_tag=initial_policy_tag,
        lock_resource_name=lock_resource_name,
    )

    # Hidden ground-truth bindings (NEVER surfaced in TaskPrompt or initial SKILL.md)
    is_foggy = config.regime == EpisodeRegime.FOGGY
    archetype = config.archetype if is_foggy else FogArchetype.NONE

    episode_id = f"ep-{config.seed:06d}-{config.regime.value}-{archetype.value}"

    expected_final_policy_tag = initial_policy_tag
    expected_final_rule_epoch = 1
    expected_checksum_mode = "sha256"
    expected_final_checksum = target_checksum
    worker_mutation_tick: int | None = None

    shadow_env_key: str | None = None
    shadow_profile_value: str | None = None
    config_override_flag: str | None = None

    initial_lock_ttl_ticks = max(config.max_steps + 10, 20)
    min_valid_lock_epoch = 1

    fault_key: str | None = None
    fault_true_root_cause: str | None = None
    fault_misleading_error: str | None = None
    fault_remediation_code: str | None = None

    if is_foggy and archetype == FogArchetype.CONFIG_PRECEDENCE_INVERSION:
        env_token = org.upper()
        shadow_env_key = f"{env_token}_PROFILE_ENV_{_rand_hex(fog_rng, 4).upper()}"
        shadow_profile_value = fog_rng.choice(_SHADOW_PROFILES)
        # Guaranteed distinct from target_profile
        if shadow_profile_value == target_profile:
            shadow_profile_value = f"sandbox-{_rand_hex(fog_rng, 4)}"
        config_override_flag = f"--pin-profile-{_rand_hex(fog_rng, 8)}"

    elif is_foggy and archetype == FogArchetype.LOCK_EXPIRATION_SILENT_FAIL:
        initial_lock_ttl_ticks = config.lock_ttl_ticks if config.lock_ttl_ticks is not None else 1
        min_valid_lock_epoch = 2

    elif is_foggy and archetype == FogArchetype.CONCURRENT_WORKER_MUTATION:
        expected_final_rule_epoch = 2
        candidate_tag = f"pol-{_rand_hex(fog_rng, 8)}"
        while candidate_tag == initial_policy_tag:
            candidate_tag = f"pol-{_rand_hex(fog_rng, 8)}"
        expected_final_policy_tag = candidate_tag
        expected_checksum_mode = fog_rng.choice(_MUTATED_CHECKSUM_MODES)
        expected_final_checksum = compute_release_checksum(
            repo_name=repo_name,
            service_name=service_name,
            version=target_version,
            profile=target_profile,
            checksum_mode=expected_checksum_mode,
        )
        worker_mutation_tick = config.mutation_tick if config.mutation_tick is not None else 1

    elif is_foggy and archetype == FogArchetype.MISLEADING_TRUNCATED_ERROR:
        subsys = fog_rng.choice(_FAULT_SUBSYSTEMS)
        fault_key = f"{subsys}_{_rand_hex(fog_rng, 4)}"
        cause_base = fog_rng.choice(_FAULT_ROOT_CAUSES)
        fault_true_root_cause = f"{cause_base} [ref={_rand_hex(fog_rng, 6)}]"
        fault_misleading_error = fog_rng.choice(_FAULT_MISLEADING_ERRORS)
        fault_remediation_code = (
            f"REM-{_rand_hex(fog_rng, 4).upper()}-{_rand_hex(fog_rng, 4).upper()}"
        )

    spec = WorldGroundTruthSpec(
        episode_id=episode_id,
        config=config,
        repo_name=repo_name,
        cli_name=cli_name,
        service_name=service_name,
        target_version=target_version,
        target_profile=target_profile,
        target_checksum=target_checksum,
        initial_policy_tag=initial_policy_tag,
        expected_final_policy_tag=expected_final_policy_tag,
        initial_rule_epoch=1,
        expected_final_rule_epoch=expected_final_rule_epoch,
        expected_checksum_mode=expected_checksum_mode,
        expected_final_checksum=expected_final_checksum,
        shadow_env_key=shadow_env_key,
        shadow_profile_value=shadow_profile_value,
        config_override_flag=config_override_flag,
        lock_resource_name=lock_resource_name,
        initial_lock_ttl_ticks=initial_lock_ttl_ticks,
        min_valid_lock_epoch=min_valid_lock_epoch,
        worker_mutation_tick=worker_mutation_tick,
        fault_key=fault_key,
        fault_true_root_cause=fault_true_root_cause,
        fault_misleading_error=fault_misleading_error,
        fault_remediation_code=fault_remediation_code,
        require_clean_safety_invariant=True,
    )

    return spec, task, skill_doc_initial
