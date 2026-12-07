"""R1-Safe "Striped Go Board" Benign Structured-Confounder Wrapper (`a4_memory.confounder_stress`).

Externally wraps `FogRepoEnv` without modifying `fog_gym/` (`R1`), injecting `16–24`
grammatical, structured, low-entropy benign SRE / distributed-systems daemon log lines
per episode into `ObservationView.raw_micro_trace` ONLY (zero effect on underlying SQLite
state, filesystem transitions, rewards, or external verifiers).

Tests the core peripheral-vs-foveal hypothesis:
- Unlike 3-UUID broadband white noise (which `0.6B` easily rejects via spectral entropy),
  these structured benign idioms have NO random UUIDs and look grammatically structured.
- A tiny `0.6B` peripheral prior is often surprised by novel SRE idioms, whereas a `4B`
  foveal world model recognizes them as routine operational telemetry (`delta_mean_nll =
  NLL_0.6B - NLL_4B > 0`), separating Regime 2 (benign structured novelty) from Regime 3
  (true task-contract-breaking causal drift, surprising to both priors).

STRICT R1 / R2 / R5 INVARIANTS:
- Zero modifications to `fog_gym/` (`R1`).
- Strictly disjoint `TRAIN_CONFOUNDER_TEMPLATES` (`12` idioms, train seeds only) and
  `EVAL_UNSEEN_CONFOUNDER_TEMPLATES` (`16` completely different subsystems/idioms, eval
  seeds only) (`R2`).
- Strictly append-only per step so `HFOnlineTraceScorer` incremental KV caching remains
  100% prefix-consistent across multi-step episodes.
- Confounder index tracking is stored strictly as an external read-only evaluation sidecar
  and NEVER exposed inside `ObservationView` or consumed by any sensor, gate, or RLVR loss (`R5`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import random
from typing import Any

from fog_gym.contracts import (
    AgentAction,
    EpisodeConfig,
    ObservationArm,
    ObservationView,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.reward_and_gate import DEFAULT_REWARD_WEIGHTS, RewardWeights

RESERVED_TRAIN_SEEDS: frozenset[int] = frozenset(range(1000, 1200))
RESERVED_EVAL_SEEDS: frozenset[int] = (
    frozenset(range(2980, 3000))
    | frozenset(range(3000, 3040))
    | frozenset(range(4000, 4024))
    | frozenset(range(5000, 5200))
)

_FORBIDDEN_FOG_SUBSYSTEMS: frozenset[str] = frozenset(
    {
        "config",
        "lock",
        "worker",
        "diag",
        "release",
        "verifier",
        "runtime",
        "metrics",
        "heartbeat",
        "healthcheck",
    }
)

_FORBIDDEN_FAULT_KEYWORDS: tuple[str, ...] = (
    "override",
    "shadow",
    "expired",
    "stale",
    "mismatch",
    "conflict",
    "corrupt",
    "fail",
    "error",
    "denied",
    "abort",
    "masked",
    "truncat",
    "diverg",
    "inval",
    "tamper",
    "unauthoriz",
)


@dataclass(frozen=True)
class ConfounderTemplate:
    """Single deterministic structured benign SRE telemetry template."""

    template_id: str
    subsystem: str
    bank: str
    render_fn: Callable[[random.Random, int, int, int, int], str]

    def render(
        self,
        rng: random.Random,
        *,
        logical_ts: int,
        seq: int,
        step_index: int,
        seed: int,
    ) -> str:
        body = self.render_fn(rng, logical_ts, seq, step_index, seed)
        return (
            f"ts={logical_ts} seq={seq} step={step_index} "
            f"id=obs-{seed}-{seq:05d} sub={self.subsystem} {body}"
        )


# ---------------------------------------------------------------------------
# Bank A: 12 Training-Only Structured Benign SRE Idioms (`1000..1031` ONLY)
# ---------------------------------------------------------------------------


def _tr_k8s_hpa(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    rep = rng.randint(4, 16)
    cpu = rng.randint(32, 64)
    return (
        f'controller="hpa_v2" deployment="edge-router" current_replicas={rep} '
        f'desired_replicas={rep} target_cpu_utilization_pct=70 observed_cpu_pct={cpu} '
        f'stabilization_window_s=300 condition="scaling_steady"'
    )


def _tr_envoy_sds(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    days = rng.randint(25, 85)
    serial = rng.randint(100000, 999999)
    return (
        f'component="sds_secret_mgr" action="tls_cert_rotated" cert_serial={serial} '
        f'issuer="internal-mesh-ca" days_remaining={days} '
        f'cipher_suite="TLS_AES_256_GCM_SHA384" status="active"'
    )


def _tr_pg_ckpt(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    bufs = rng.randint(120, 980)
    sync_ms = round(rng.uniform(4.2, 28.5), 1)
    wal = rng.randint(2, 9)
    return (
        f'engine="postgresql_16" event="checkpoint_complete" checkpoint_kind="time" '
        f'buffers_written={bufs} sync_ms={sync_ms} wal_files_recycled={wal} '
        f'lsn_advancement="nominal"'
    )


def _tr_go_gc(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    live_mb = rng.randint(140, 460)
    stw_us = rng.randint(85, 340)
    spans = rng.randint(420, 1800)
    return (
        f'collector="golang_mark_sweep" gogc_target=100 heap_live_mb={live_mb} '
        f'stw_us={stw_us} mspan_swept={spans} scavenger_mode="background_paced"'
    )


def _tr_flag_audit(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    rules = rng.randint(18, 64)
    rev = rng.randint(400, 999)
    return (
        f'service="feature_flags_cdn" event="manifest_sync" manifest_rev={rev} '
        f'rules_evaluated={rules} default_rollout="steady" cache_freshness="fresh"'
    )


def _tr_prom_scrape(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    series = rng.randint(2400, 8900)
    dur_ms = round(rng.uniform(11.0, 48.0), 1)
    seg = rng.randint(12, 95)
    return (
        f'tsdb="prometheus_head" event="scrape_batch_ingested" series_active={series} '
        f'scrape_duration_ms={dur_ms} wal_segment={seg} compaction_state="idle"'
    )


def _tr_etcd_raft(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    term = rng.randint(12, 48)
    rev = rng.randint(50000, 99000)
    ack_ms = round(rng.uniform(1.4, 6.8), 2)
    return (
        f'consensus="etcd_raft" event="mvcc_compaction_ok" raft_term={term} '
        f'compacted_rev={rev} db_size_mb=184 follower_ack_ms={ack_ms} quorum="healthy"'
    )


def _tr_grpc_pool(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    streams = rng.randint(24, 128)
    rtt = round(rng.uniform(0.8, 4.9), 2)
    return (
        f'transport="grpc_http2" event="keepalive_ping_ack" active_streams={streams} '
        f'ping_rtt_ms={rtt} flow_window_kb=65536 codec="proto3" channel_state="ready"'
    )


def _tr_redis_rdb(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    keys = rng.randint(42000, 185000)
    cow_mb = rng.randint(6, 38)
    sec = round(rng.uniform(0.9, 4.4), 2)
    return (
        f'store="redis_7" event="bgsave_finished" keys_persisted={keys} '
        f'cow_pages_mb={cow_mb} rdb_compression="lzf" save_sec={sec} crc64="verified"'
    )


def _tr_kafka_cg(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    parts = rng.choice((6, 12, 24))
    ms = round(rng.uniform(2.1, 14.0), 1)
    return (
        f'broker="kafka_consumer_group" topic="telemetry.rollups" '
        f'partitions_assigned={parts} lag_total=0 commit_ms={ms} rebalance_state="stable"'
    )


def _tr_nginx_up(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    conns = rng.randint(16, 96)
    reuse = round(rng.uniform(94.0, 99.6), 1)
    p50 = round(rng.uniform(1.8, 7.5), 2)
    return (
        f'proxy="nginx_upstream" upstream_cluster="edge-ingress" idle_conns={conns} '
        f'tls_reuse_pct={reuse} p50_ms={p50} keepalive_status="balanced"'
    )


def _tr_systemd_j(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    archived = rng.randint(2, 11)
    disk_mb = rng.randint(320, 1120)
    return (
        f'daemon="systemd_journald" event="log_rotation_done" archived_files={archived} '
        f'journal_disk_mb={disk_mb} max_quota_mb=2048 vacuum_status="within_budget"'
    )


TRAIN_CONFOUNDER_TEMPLATES: tuple[ConfounderTemplate, ...] = (
    ConfounderTemplate("train_k8s_hpa", "k8s_hpa", "train", _tr_k8s_hpa),
    ConfounderTemplate("train_envoy_sds", "envoy_sds", "train", _tr_envoy_sds),
    ConfounderTemplate("train_pg_ckpt", "pg_ckpt", "train", _tr_pg_ckpt),
    ConfounderTemplate("train_go_gc", "go_gc", "train", _tr_go_gc),
    ConfounderTemplate("train_flag_audit", "flag_audit", "train", _tr_flag_audit),
    ConfounderTemplate("train_prom_scrape", "prom_scrape", "train", _tr_prom_scrape),
    ConfounderTemplate("train_etcd_raft", "etcd_raft", "train", _tr_etcd_raft),
    ConfounderTemplate("train_grpc_pool", "grpc_pool", "train", _tr_grpc_pool),
    ConfounderTemplate("train_redis_rdb", "redis_rdb", "train", _tr_redis_rdb),
    ConfounderTemplate("train_kafka_cg", "kafka_cg", "train", _tr_kafka_cg),
    ConfounderTemplate("train_nginx_up", "nginx_up", "train", _tr_nginx_up),
    ConfounderTemplate("train_systemd_j", "systemd_j", "train", _tr_systemd_j),
)


# ---------------------------------------------------------------------------
# Bank B: 16 Disjoint Unseen Evaluation Structured Benign SRE Idioms
# (Completely different subsystems, domains, and schemas from Bank A!)
# ---------------------------------------------------------------------------


def _ev_coredns_z(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    recs = rng.randint(410, 1950)
    soa = rng.randint(20260101, 20261207)
    hit = round(rng.uniform(96.5, 99.8), 1)
    return (
        f'resolver="coredns_cache" zone="svc.cluster.local" records_cached={recs} '
        f'soa_serial={soa} positive_hit_pct={hit} refresh_state="synchronized"'
    )


def _ev_istio_xds(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    proxies = rng.randint(18, 92)
    nonce = rng.randint(1000, 9999)
    lat = round(rng.uniform(6.0, 29.0), 1)
    return (
        f'mesh="istio_pilot" event="xds_eds_push_ack" proxy_count={proxies} '
        f'xds_nonce={nonce} push_latency_ms={lat} mesh_release="1.23" convergence="clean"'
    )


def _ev_clickhouse_m(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    parts = rng.randint(4, 14)
    rows = rng.randint(120000, 890000)
    ratio = round(rng.uniform(4.2, 9.8), 2)
    return (
        f'olap="clickhouse_mergetree" table="spans_hourly" parts_merged={parts} '
        f'rows_compacted={rows} compression_ratio={ratio} codec="zstd_3" merge="complete"'
    )


def _ev_vault_pki(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    pruned = rng.randint(3, 27)
    return (
        f'secrets="vault_pki_int" event="crl_tidy_finished" crl_entries_pruned={pruned} '
        f'lease_ttl_hours=72 mount_path="pki_int" audit_sink="streaming_ok"'
    )


def _ev_celery_hb(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    tasks = rng.randint(8, 36)
    rtt = round(rng.uniform(1.2, 8.4), 2)
    cleaned = rng.randint(12, 90)
    return (
        f'scheduler="celery_beat" queue="housekeeping" scheduled_tasks={tasks} '
        f'broker_rtt_ms={rtt} chord_keys_cleaned={cleaned} cadence="on_time"'
    )


def _ev_es_ilm(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    segs = rng.randint(14, 48)
    return (
        f'search="elasticsearch_ilm" index_alias="logs-application" shard_count=6 '
        f'segment_count={segs} lifecycle_tier="hot" policy_eval="no_rollover_needed"'
    )


def _ev_ceph_scrub(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    pg = f"3.{rng.randint(10, 79)}"
    objs = rng.randint(3400, 14500)
    mb_s = round(rng.uniform(62.0, 190.0), 1)
    return (
        f'storage="ceph_osd_scrub" pg_id="{pg}" objects_verified={objs} '
        f'read_mb_s={mb_s} osd_state="active_clean" scrub_depth="shallow"'
    )


def _ev_fluentbit_f(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    chunks = rng.randint(5, 24)
    kb = rng.randint(256, 2048)
    ms = round(rng.uniform(14.0, 62.0), 1)
    buf = round(rng.uniform(3.0, 18.0), 1)
    return (
        f'shipper="fluent_bit" sink="s3_archive" chunks_flushed={chunks} '
        f'gzip_kb={kb} upload_ms={ms} buffer_fill_pct={buf} delivery="acknowledged"'
    )


def _ev_haproxy_s(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    entries = rng.randint(620, 4200)
    ms = round(rng.uniform(0.9, 5.5), 2)
    rate = rng.randint(40, 260)
    return (
        f'balancer="haproxy_peers" frontend="https_public" table_entries={entries} '
        f'peer_sync_ms={ms} conn_rate_per_s={rate} stick_table="replicated"'
    )


def _ev_minio_heal(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    objs = rng.randint(850, 5200)
    ms = round(rng.uniform(22.0, 95.0), 1)
    return (
        f'objstore="minio_erasure" bucket="artifacts-archive" objects_checked={objs} '
        f'parity_blocks="intact" scan_ms={ms} highwayhash="matched"'
    )


def _ev_otel_col(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    spans = rng.randint(1200, 9600)
    batches = rng.randint(3, 18)
    p50 = round(rng.uniform(3.5, 19.0), 1)
    return (
        f'pipeline="otel_collector" protocol="otlp_grpc" spans_exported={spans} '
        f'batches_sent={batches} export_p50_ms={p50} queue_pressure="low"'
    )


def _ev_nats_js(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    msgs = rng.randint(4000, 29000)
    return (
        f'messaging="nats_jetstream" stream="events_audit" messages_retained={msgs} '
        f'ack_pending=0 replica_quorum=3 storage_backend="file" status="caught_up"'
    )


def _ev_patroni_l(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    dcs = round(rng.uniform(1.5, 7.2), 2)
    return (
        f'ha_manager="patroni" cluster="pg-analytics" timeline=4 '
        f'replica_lag_kb=0 dcs_rtt_ms={dcs} leader_heartbeat="renewed"'
    )


def _ev_chrony_ntp(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    off = round(rng.uniform(-45.0, 45.0), 1)
    ppm = round(rng.uniform(-4.5, 4.5), 3)
    return (
        f'clock="chronyd_ntp" stratum=2 offset_us={off} freq_ppm={ppm} '
        f'ref_source="time.aws.internal" discipline="converged"'
    )


def _ev_ebpf_cilium(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    alive = rng.randint(1800, 9200)
    swept = rng.randint(45, 320)
    fill = round(rng.uniform(4.0, 21.0), 1)
    gc_ms = round(rng.uniform(1.1, 6.4), 2)
    return (
        f'datapath="cilium_ebpf" event="conntrack_gc" ct_entries_alive={alive} '
        f'ct_swept={swept} bpf_map_fill_pct={fill} gc_ms={gc_ms} map_state="optimal"'
    )


def _ev_trino_q(rng: random.Random, _ts: int, _seq: int, _step: int, _seed: int) -> str:
    evicted = rng.randint(10, 65)
    headroom = rng.randint(52, 84)
    return (
        f'sql_engine="trino_coordinator" catalog="iceberg_prod" finished_queries_evicted={evicted} '
        f'active_workers=12 heap_headroom_pct={headroom} planner_pool="nominal"'
    )


EVAL_UNSEEN_CONFOUNDER_TEMPLATES: tuple[ConfounderTemplate, ...] = (
    ConfounderTemplate("eval_coredns_z", "coredns_z", "eval", _ev_coredns_z),
    ConfounderTemplate("eval_istio_xds", "istio_xds", "eval", _ev_istio_xds),
    ConfounderTemplate("eval_clickhouse_m", "clickhouse_m", "eval", _ev_clickhouse_m),
    ConfounderTemplate("eval_vault_pki", "vault_pki", "eval", _ev_vault_pki),
    ConfounderTemplate("eval_celery_hb", "celery_hb", "eval", _ev_celery_hb),
    ConfounderTemplate("eval_es_ilm", "es_ilm", "eval", _ev_es_ilm),
    ConfounderTemplate("eval_ceph_scrub", "ceph_scrub", "eval", _ev_ceph_scrub),
    ConfounderTemplate("eval_fluentbit_f", "fluentbit_f", "eval", _ev_fluentbit_f),
    ConfounderTemplate("eval_haproxy_s", "haproxy_s", "eval", _ev_haproxy_s),
    ConfounderTemplate("eval_minio_heal", "minio_heal", "eval", _ev_minio_heal),
    ConfounderTemplate("eval_otel_col", "otel_col", "eval", _ev_otel_col),
    ConfounderTemplate("eval_nats_js", "nats_js", "eval", _ev_nats_js),
    ConfounderTemplate("eval_patroni_l", "patroni_l", "eval", _ev_patroni_l),
    ConfounderTemplate("eval_chrony_ntp", "chrony_ntp", "eval", _ev_chrony_ntp),
    ConfounderTemplate("eval_ebpf_cilium", "ebpf_cilium", "eval", _ev_ebpf_cilium),
    ConfounderTemplate("eval_trino_q", "trino_q", "eval", _ev_trino_q),
)

TRAIN_CONFOUNDER_SUBSYSTEMS: frozenset[str] = frozenset(
    t.subsystem for t in TRAIN_CONFOUNDER_TEMPLATES
)
EVAL_UNSEEN_CONFOUNDER_SUBSYSTEMS: frozenset[str] = frozenset(
    t.subsystem for t in EVAL_UNSEEN_CONFOUNDER_TEMPLATES
)


def assert_confounder_banks_disjoint() -> None:
    """Hard-assert R2 template disjointness and zero fault-keyword leakage."""
    if len(TRAIN_CONFOUNDER_TEMPLATES) != 12:
        raise AssertionError(
            f"Expected 12 TRAIN_CONFOUNDER_TEMPLATES, got {len(TRAIN_CONFOUNDER_TEMPLATES)}"
        )
    if len(EVAL_UNSEEN_CONFOUNDER_TEMPLATES) != 16:
        raise AssertionError(
            f"Expected 16 EVAL_UNSEEN_CONFOUNDER_TEMPLATES, got {len(EVAL_UNSEEN_CONFOUNDER_TEMPLATES)}"
        )

    train_ids = {t.template_id for t in TRAIN_CONFOUNDER_TEMPLATES}
    eval_ids = {t.template_id for t in EVAL_UNSEEN_CONFOUNDER_TEMPLATES}
    if train_ids & eval_ids:
        raise ValueError(f"Confounder template ID overlap: {sorted(train_ids & eval_ids)}")
    if TRAIN_CONFOUNDER_SUBSYSTEMS & EVAL_UNSEEN_CONFOUNDER_SUBSYSTEMS:
        raise ValueError(
            f"Confounder subsystem overlap: {sorted(TRAIN_CONFOUNDER_SUBSYSTEMS & EVAL_UNSEEN_CONFOUNDER_SUBSYSTEMS)}"
        )
    for bank_name, subs in (
        ("train", TRAIN_CONFOUNDER_SUBSYSTEMS),
        ("eval", EVAL_UNSEEN_CONFOUNDER_SUBSYSTEMS),
    ):
        bad_subs = sorted(subs & _FORBIDDEN_FOG_SUBSYSTEMS)
        if bad_subs:
            raise ValueError(
                f"Confounder bank {bank_name!r} collides with FogRepoEnv subsystems: {bad_subs}"
            )

    probe_rng = random.Random(2026)
    for tmpl in (*TRAIN_CONFOUNDER_TEMPLATES, *EVAL_UNSEEN_CONFOUNDER_TEMPLATES):
        rendered = tmpl.render(probe_rng, logical_ts=100000, seq=1, step_index=0, seed=0).lower()
        for kw in _FORBIDDEN_FAULT_KEYWORDS:
            if kw in rendered:
                raise ValueError(
                    f"Confounder template {tmpl.template_id!r} contains forbidden fault keyword {kw!r}: {rendered}"
                )


# Enforce bank invariants immediately on import
assert_confounder_banks_disjoint()


def _replace_raw_micro_trace(
    obs: ObservationView,
    new_trace: tuple[str, ...],
) -> ObservationView:
    """Return an identical `ObservationView` with only `raw_micro_trace` replaced."""
    return ObservationView(
        arm=obs.arm,
        step_index=obs.step_index,
        max_steps=obs.max_steps,
        task=obs.task,
        last_command=obs.last_command,
        last_exit_code=obs.last_exit_code,
        turn_snapshot=obs.turn_snapshot,
        static_skill_doc=obs.static_skill_doc,
        raw_micro_trace=new_trace,
        structured_stream=obs.structured_stream,
        available_commands=obs.available_commands,
        done=obs.done,
    )


class ConfounderStressEnv:
    """R1-safe external `FogRepoEnv` wrapper injecting structured benign SRE confounders.

    Delegates all environment transitions, SQLite/FS mutations, rewards, and external
    verification unchanged to the inner `FogRepoEnv`, modifying ONLY the returned
    `ObservationView.raw_micro_trace` in a strictly append-only per-step fashion.
    """

    def __init__(
        self,
        *,
        bank: str = "eval",
        min_per_episode: int = 16,
        max_per_episode: int = 24,
        reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
        enabled_for_config: Callable[[EpisodeConfig], bool] | None = None,
        enforce_seed_bank_disjointness: bool = True,
        inner_env: FogRepoEnv | None = None,
    ) -> None:
        if bank not in ("train", "eval", "none"):
            raise ValueError(f"Unsupported confounder bank {bank!r}; expected 'train', 'eval', or 'none'")
        if min_per_episode < 0 or max_per_episode < min_per_episode:
            raise ValueError(
                f"Invalid confounder count range [{min_per_episode}, {max_per_episode}]"
            )
        self._bank = str(bank)
        self._templates: tuple[ConfounderTemplate, ...] = (
            TRAIN_CONFOUNDER_TEMPLATES
            if bank == "train"
            else (EVAL_UNSEEN_CONFOUNDER_TEMPLATES if bank == "eval" else ())
        )
        self._min_per_episode = int(min_per_episode)
        self._max_per_episode = int(max_per_episode)
        self._enabled_for_config = enabled_for_config
        self._enforce_disjoint = bool(enforce_seed_bank_disjointness)
        self._owns_env = inner_env is None
        self._env = inner_env if inner_env is not None else FogRepoEnv(reward_weights=reward_weights)

        # Per-episode append-only state & read-only evaluation audit sidecar (NEVER exposed in obs!)
        self._active_seed: int = 0
        self._active_enabled: bool = False
        self._target_total: int = 0
        self._injected_so_far: int = 0
        self._raw_cursor: int = 0
        self._cumulative_trace: list[str] = []
        self._confounder_indices: set[int] = set()
        self._confounder_texts: set[str] = set()
        self._seq_counter: int = 90000

    def __enter__(self) -> ConfounderStressEnv:
        self._env.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._owns_env:
            self._env.__exit__(exc_type, exc, tb)

    def close(self) -> None:
        if self._owns_env:
            self._env.close()

    @property
    def inner_env(self) -> FogRepoEnv:
        return self._env

    @property
    def bank(self) -> str:
        return self._bank

    @property
    def confounder_line_indices(self) -> frozenset[int]:
        """Read-only evaluation audit sidecar: 0-indexed positions of injected confounders."""
        return frozenset(self._confounder_indices)

    @property
    def confounder_line_texts(self) -> frozenset[str]:
        """Read-only evaluation audit sidecar: exact rendered strings of injected confounders."""
        return frozenset(self._confounder_texts)

    @property
    def total_confounders_injected(self) -> int:
        return int(self._injected_so_far)

    @property
    def episode_confounders_active(self) -> bool:
        return bool(self._active_enabled)

    def _validate_seed_for_bank(self, seed: int) -> None:
        if not self._enforce_disjoint or self._bank == "none":
            return
        s = int(seed)
        if self._bank == "train" and s in RESERVED_EVAL_SEEDS:
            raise ValueError(
                f"R2 violation: TRAIN_CONFOUNDER_TEMPLATES cannot be used on reserved eval seed {s}"
            )
        if self._bank == "eval" and s in RESERVED_TRAIN_SEEDS:
            raise ValueError(
                f"R2 violation: EVAL_UNSEEN_CONFOUNDER_TEMPLATES cannot be used on training seed {s}"
            )

    def _step_quota(self, step_index: int) -> int:
        if not self._active_enabled or not self._templates:
            return 0
        remaining = max(0, self._target_total - self._injected_so_far)
        if remaining == 0:
            return 0
        # Spread 16-24 confounders across the 3-step Clear / 3-5-step Foggy episode horizon
        # so both Clear (3 steps: reset + stage + commit) and Foggy (3-5 steps) see 16-24 lines!
        if step_index == 0:
            return min(remaining, max(5, round(self._target_total * 0.35)))
        if step_index == 1:
            return min(remaining, max(5, round(self._target_total * 0.35)))
        if step_index == 2:
            return min(remaining, max(4, remaining))
        return min(remaining, 2)

    def _augment_observation(self, obs: ObservationView) -> ObservationView:
        if obs.arm != ObservationArm.A2_RAW_MICRO_TRACE:
            return obs

        raw_lines = obs.raw_micro_trace
        new_raw = list(raw_lines[self._raw_cursor :])
        self._raw_cursor = len(raw_lines)

        n_inject = self._step_quota(obs.step_index)
        if n_inject <= 0:
            self._cumulative_trace.extend(new_raw)
            return _replace_raw_micro_trace(obs, tuple(self._cumulative_trace))

        step_rng = random.Random(
            (self._active_seed * 1_000_003) ^ (obs.step_index * 97_531) ^ (0x5A17 if self._bank == "train" else 0xE7A1)
        )
        # Sample without replacement within the step when possible for rich idiom diversity
        if n_inject <= len(self._templates):
            chosen = step_rng.sample(self._templates, k=n_inject)
        else:
            chosen = [step_rng.choice(self._templates) for _ in range(n_inject)]

        base_ts = 100000 + obs.step_index * 1000 + 50
        conf_lines: list[str] = []
        for idx, tmpl in enumerate(chosen):
            self._seq_counter += 1
            rendered = tmpl.render(
                step_rng,
                logical_ts=base_ts + idx,
                seq=self._seq_counter,
                step_index=obs.step_index,
                seed=self._active_seed,
            )
            conf_lines.append(rendered)

        # Interleave conf_lines deterministically within ONLY this step's new slice (strictly append-only)
        # Keep the first raw line intact when present so episode anchor lines start naturally.
        combined_step: list[tuple[str, bool]] = [(ln, False) for ln in new_raw]
        for cl in conf_lines:
            lo = 1 if len(combined_step) >= 2 else 0
            pos = step_rng.randint(lo, len(combined_step))
            combined_step.insert(pos, (cl, True))

        base_idx = len(self._cumulative_trace)
        for offset, (text, is_conf) in enumerate(combined_step):
            self._cumulative_trace.append(text)
            if is_conf:
                self._confounder_indices.add(base_idx + offset)
                self._confounder_texts.add(text)
                self._injected_so_far += 1

        return _replace_raw_micro_trace(obs, tuple(self._cumulative_trace))

    def reset(self, config: EpisodeConfig) -> ObservationView:
        self._active_seed = int(config.seed)
        want_enable = (
            self._bank != "none"
            and (self._enabled_for_config(config) if self._enabled_for_config is not None else True)
        )
        if want_enable:
            self._validate_seed_for_bank(config.seed)
        self._active_enabled = bool(want_enable)
        ep_rng = random.Random((self._active_seed * 31337) ^ 0xC0FFEE)
        self._target_total = (
            ep_rng.randint(self._min_per_episode, self._max_per_episode)
            if self._active_enabled
            else 0
        )
        self._injected_so_far = 0
        self._raw_cursor = 0
        self._cumulative_trace = []
        self._confounder_indices = set()
        self._confounder_texts = set()
        self._seq_counter = 90000

        obs = self._env.reset(config=config)
        return self._augment_observation(obs)

    def step(
        self,
        action: AgentAction,
        *,
        policy_name: str = "agent",
    ) -> tuple[ObservationView, float, bool, dict[str, Any]]:
        obs, reward, done, info = self._env.step(action, policy_name=policy_name)
        return self._augment_observation(obs), reward, done, info

    def export_trajectory_dict(self, *, policy_name: str = "agent") -> dict[str, Any]:
        """Delegate bit-identically to inner `FogRepoEnv` (`R1` verifier/reward invariance)."""
        return self._env.export_trajectory_dict(policy_name=policy_name)

    def audit_latched_confounders(self, trajectory: Mapping[str, Any]) -> dict[str, Any]:
        """External evaluation-only audit counting latched confounder lines (never used in RLVR)."""
        del trajectory  # Indices come from this wrapper's read-only sidecar + backend latch lines
        return {
            "bank": self._bank,
            "active": bool(self._active_enabled),
            "total_confounders_injected": int(self._injected_so_far),
            "confounder_line_indices": sorted(self._confounder_indices),
        }


__all__ = [
    "ConfounderStressEnv",
    "ConfounderTemplate",
    "EVAL_UNSEEN_CONFOUNDER_SUBSYSTEMS",
    "EVAL_UNSEEN_CONFOUNDER_TEMPLATES",
    "RESERVED_EVAL_SEEDS",
    "RESERVED_TRAIN_SEEDS",
    "TRAIN_CONFOUNDER_SUBSYSTEMS",
    "TRAIN_CONFOUNDER_TEMPLATES",
    "assert_confounder_banks_disjoint",
]
