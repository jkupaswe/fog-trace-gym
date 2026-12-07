#!/usr/bin/env python3
"""Stage 2B-1 Pure PyTorch + Transformers + PEFT LoRA SFT Trainer (Zero `trl` / `bitsandbytes`).

Trains a `bfloat16` LoRA adapter on strictly disjoint `OraclePolicy` A4 trajectories
(`train_sft.jsonl`, `val_sft.jsonl`) rendered with the exact inference chat template
(`apply_chat_template(..., enable_thinking=False)`), masking every non-assistant token
to `-100` so cross-entropy optimizes strictly on target JSON action tokens.

Features:
- Zero `trl` and zero `bitsandbytes` dependencies (pure `torch`, `transformers`, `peft`).
- Gradient checkpointing + `enable_input_require_grads()` + cosine LR with warmup.
- Defense-in-depth seed-disjointness assertion rejecting reserved Stage 2A seeds `2980..3039`.
- Per-epoch validation assistant-token cross-entropy loss + greedy JSON-validity & command
  accuracy check via `parse_policy_action_text`.
- Saves best PEFT adapter to `<output-dir>/adapter/` and full telemetry to `train_metrics.json`.
- Supports `--dry-run` on CPU (without `torch`/`transformers`/`peft`) to verify dataset
  schema, seed disjointness, and exact assistant-only `-100` label masking.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/train_stage2b1_sft.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.contracts import ActionCommand
from fog_gym.runner.harness import _read_contracts_sha256

from a4_memory.backend import parse_policy_action_text

RESERVED_OOD_SNR98_SEEDS: frozenset[int] = frozenset(range(4000, 4024))
RESERVED_STAGE2A_SEEDS: frozenset[int] = frozenset(range(2980, 3040)) | RESERVED_OOD_SNR98_SEEDS
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_ALL_AVAILABLE_COMMANDS: tuple[ActionCommand, ...] = tuple(ActionCommand)


class _SimpleDryRunTokenizer:
    """Deterministic whitespace/punctuation tokenizer for CPU `--dry-run` masking checks."""

    eos_token: str = "<|im_end|>"
    eos_token_id: int = 2
    pad_token_id: int = 0
    chat_template: str = "simple_chatml"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1, "<|im_end|>": 2}
        self._id_to_tok: dict[int, str] = {0: "<pad>", 1: "<unk>", 2: "<|im_end|>"}
        self._pat = re.compile(r"<\|[^|]+\|>|\s+|[A-Za-z0-9_]+|.")

    def _intern(self, tok: str) -> int:
        tid = self._vocab.get(tok)
        if tid is None:
            tid = len(self._vocab)
            self._vocab[tok] = tid
            self._id_to_tok[tid] = tok
        return tid

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        if tokenize:
            raise ValueError("Use tokenize=False")
        parts: list[str] = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            if not enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self._intern(tok) for tok in self._pat.findall(text)]

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        toks = [self._id_to_tok.get(int(i), "") for i in token_ids]
        if skip_special_tokens:
            toks = [t for t in toks if not (t.startswith("<|") and t.endswith("|>"))]
        return "".join(toks)


def _encode_ids_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode text into raw token IDs with `add_special_tokens=False`."""
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        ids = encode_fn(text, add_special_tokens=False)
        return [int(t) for t in ids]
    out = tokenizer(text, add_special_tokens=False)
    ids = out["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


def render_chat_prefix_and_full(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool = False,
) -> tuple[str, str]:
    """Render `(prefix_text, full_text)` matching `HFPolicyGenerator._render_chat_prompt` verbatim.

    Guarantees `full_text.startswith(prefix_text)` so assistant-only label masking aligns
    precisely with Qwen3 `enable_thinking=False` generation prompts (including any empty
    `<think>\\n\\n</think>\\n\\n` prefix inserted by `add_generation_prompt=True`).
    """
    if len(messages) < 2:
        raise ValueError(f"SFT example must have >= 2 messages, got {len(messages)}")
    if str(messages[-1].get("role", "")) != "assistant":
        raise ValueError(
            f"Final message in SFT example must have role='assistant', got {messages[-1].get('role')!r}"
        )

    msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    prefix_msgs = msg_list[:-1]
    assistant_content = msg_list[-1]["content"]

    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    has_template = callable(apply_fn) and bool(getattr(tokenizer, "chat_template", None))

    if has_template:
        try:
            prefix_text = str(
                apply_fn(
                    prefix_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            prefix_text = str(
                apply_fn(
                    prefix_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        try:
            full_candidate = str(
                apply_fn(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            full_candidate = str(
                apply_fn(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )

        eos_tok = str(getattr(tokenizer, "eos_token", "") or "")
        if full_candidate.startswith(prefix_text) and len(full_candidate) > len(prefix_text):
            tail = full_candidate[len(prefix_text) :]
            if eos_tok:
                # Trim post-EOS newline (e.g. Qwen3's `<|im_end|>\n`) so EOS is the final supervised token
                if tail.endswith(f"{eos_tok}\n"):
                    tail = tail[:-1]
                elif not tail.endswith(eos_tok):
                    tail = f"{tail}{eos_tok}"
            full_text = f"{prefix_text}{tail}"
        else:
            full_text = f"{prefix_text}{assistant_content}{eos_tok}"
    else:
        prefix_text = (
            "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in prefix_msgs)
            + "\n\nASSISTANT:\n"
        )
        eos_tok = str(getattr(tokenizer, "eos_token", "") or "")
        full_text = f"{prefix_text}{assistant_content}{eos_tok}"

    if not full_text.startswith(prefix_text):
        raise AssertionError("Rendered full_text does not start with prefix_text")
    return prefix_text, full_text


def _valid_eos_token_ids(tokenizer: Any) -> set[int]:
    raw = getattr(tokenizer, "eos_token_id", None)
    if raw is None:
        return set()
    if isinstance(raw, int):
        return {int(raw)}
    if isinstance(raw, (list, tuple, set)):
        return {int(x) for x in raw}
    return set()


def build_masked_sft_example(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    max_seq_len: int = 4096,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Tokenize an SFT conversation and mask every non-assistant token label to `-100`.

    Guarantees:
    - All prompt tokens up to and including the generation prompt (e.g., Qwen3's
      `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`) are masked to `-100`.
    - All assistant JSON tokens AND the closing EOS token (`<|im_end|>`) are unmasked
      (`label == input_id != -100`).

    Returns:
      `input_ids`, `attention_mask`, `labels`, `prompt_len`, `completion_len`, `truncated`.
    """
    if max_seq_len < 16:
        raise ValueError(f"max_seq_len must be >= 16, got {max_seq_len}")

    prefix_text, full_text = render_chat_prefix_and_full(
        tokenizer,
        messages,
        enable_thinking=enable_thinking,
    )
    completion_text = full_text[len(prefix_text) :]
    if not completion_text:
        raise ValueError("Assistant target completion text is empty")

    prefix_ids = _encode_ids_no_special(tokenizer, prefix_text)
    full_ids = _encode_ids_no_special(tokenizer, full_text)

    if len(full_ids) <= len(prefix_ids) or full_ids[: len(prefix_ids)] != prefix_ids:
        # BPE merge across the prompt/assistant boundary: preserve exact inference prefix_ids
        completion_ids = _encode_ids_no_special(tokenizer, completion_text)
        if not completion_ids:
            raise ValueError("Encoded assistant completion_ids is empty")
        full_ids = prefix_ids + completion_ids

    prompt_len = len(prefix_ids)
    completion_len = len(full_ids) - prompt_len
    if completion_len <= 0:
        raise ValueError("Assistant target must contribute at least 1 supervised token")

    truncated = False
    if len(full_ids) > max_seq_len:
        if completion_len >= max_seq_len:
            raise ValueError(
                f"Assistant completion alone ({completion_len} tok) exceeds max_seq_len ({max_seq_len})"
            )
        drop = len(full_ids) - max_seq_len
        full_ids = full_ids[drop:]
        prompt_len = max(0, prompt_len - drop)
        truncated = True

    labels = [-100] * prompt_len + list(full_ids[prompt_len:])
    attention_mask = [1] * len(full_ids)

    # Hard verification of assistant-only + closing EOS masking invariants
    assert len(labels) == len(full_ids) == len(attention_mask)
    if prompt_len > 0:
        assert labels[prompt_len - 1] == -100
    assert all(lbl == -100 for lbl in labels[:prompt_len])
    assert all(lbl == tid and lbl != -100 for lbl, tid in zip(labels[prompt_len:], full_ids[prompt_len:]))
    eos_tok = str(getattr(tokenizer, "eos_token", "") or "")
    valid_eos = _valid_eos_token_ids(tokenizer)
    if eos_tok and valid_eos:
        assert labels[-1] in valid_eos and full_ids[-1] in valid_eos, (
            f"Closing EOS token must be unmasked final label (got {labels[-1]}, expected in {sorted(valid_eos)})"
        )

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_len": prompt_len,
        "completion_len": len(full_ids) - prompt_len,
        "truncated": truncated,
        "prefix_text": prefix_text,
    }


def load_sft_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load an SFT JSONL file (`train_sft.jsonl` or `val_sft.jsonl`)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"SFT JSONL file not found: {p}")
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fp:
        for line_no, raw in enumerate(fp, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if not isinstance(rec, dict) or not isinstance(rec.get("messages"), list):
                raise ValueError(f"Invalid SFT record at {p}:{line_no} (missing 'messages' list)")
            records.append(rec)
    if not records:
        raise ValueError(f"SFT JSONL file is empty: {p}")
    return records


def assert_sft_splits_disjoint(
    train_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]],
    *,
    reserved_seeds: frozenset[int] = RESERVED_STAGE2A_SEEDS,
) -> dict[str, Any]:
    """Defense-in-depth disjointness guard over loaded SFT JSONL splits."""
    train_seeds = {int(r["seed"]) for r in train_records if "seed" in r and r["seed"] is not None}
    val_seeds = {int(r["seed"]) for r in val_records if "seed" in r and r["seed"] is not None}

    train_res = sorted(train_seeds.intersection(reserved_seeds))
    if train_res:
        raise ValueError(
            f"Anti-leakage violation: train_sft.jsonl contains reserved Stage 2A seeds {train_res[:10]}"
        )
    val_res = sorted(val_seeds.intersection(reserved_seeds))
    if val_res:
        raise ValueError(
            f"Anti-leakage violation: val_sft.jsonl contains reserved Stage 2A seeds {val_res[:10]}"
        )
    overlap = sorted(train_seeds.intersection(val_seeds))
    if overlap:
        raise ValueError(
            f"Split-leakage violation: train_sft.jsonl and val_sft.jsonl share seeds {overlap[:10]}"
        )
    return {
        "train_unique_seeds": len(train_seeds),
        "val_unique_seeds": len(val_seeds),
        "train_seed_range": [min(train_seeds), max(train_seeds)] if train_seeds else None,
        "val_seed_range": [min(val_seeds), max(val_seeds)] if val_seeds else None,
    }


def cosine_warmup_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup followed by cosine decay down to 0.0."""
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def run_dry_run_validation(
    *,
    train_jsonl: Path | str,
    val_jsonl: Path | str,
    output_dir: Path | str,
    max_train_seq_len: int = 4096,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """CPU-safe dry-run verifying split disjointness, JSON targets, and `-100` label masking."""
    train_records = load_sft_jsonl(train_jsonl)
    val_records = load_sft_jsonl(val_jsonl)
    seed_info = assert_sft_splits_disjoint(train_records, val_records)
    tok = tokenizer if tokenizer is not None else _SimpleDryRunTokenizer()

    def _check_split(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
        total_seq_lens: list[int] = []
        prompt_lens: list[int] = []
        comp_lens: list[int] = []
        truncated_count = 0
        valid_json_targets = 0
        for rec in records:
            sample = build_masked_sft_example(
                tok,
                rec["messages"],
                max_seq_len=max_train_seq_len,
                enable_thinking=False,
            )
            total_seq_lens.append(len(sample["input_ids"]))
            prompt_lens.append(int(sample["prompt_len"]))
            comp_lens.append(int(sample["completion_len"]))
            if sample["truncated"]:
                truncated_count += 1

            target_text = str(rec["messages"][-1]["content"])
            _act, parse_err, _reason = parse_policy_action_text(
                target_text,
                available_commands=_ALL_AVAILABLE_COMMANDS,
            )
            if not parse_err:
                valid_json_targets += 1

        return {
            "num_examples": len(records),
            "valid_json_targets": valid_json_targets,
            "target_json_valid_rate": valid_json_targets / len(records),
            "truncated_examples": truncated_count,
            "truncated_pct": (truncated_count / len(records)) * 100.0 if records else 0.0,
            "mean_seq_len": sum(total_seq_lens) / len(total_seq_lens),
            "max_seq_len_observed": max(total_seq_lens),
            "mean_prompt_len": sum(prompt_lens) / len(prompt_lens),
            "mean_completion_len": sum(comp_lens) / len(comp_lens),
            "assistant_only_masking_verified": True,
        }

    metrics: dict[str, Any] = {
        "mode": "dry_run",
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "max_train_seq_len": int(max_train_seq_len),
        "seed_disjointness": seed_info,
        "train_check": _check_split(train_records),
        "val_check": _check_split(val_records),
        "contracts_sha256": _read_contracts_sha256(),
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "train_metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def train_stage2b1_lora(
    *,
    train_jsonl: Path | str,
    val_jsonl: Path | str,
    output_dir: Path | str,
    model_id: str = "Qwen/Qwen3-4B",
    epochs: int = 2,
    lr: float = 1e-4,
    warmup_ratio: float = 0.1,
    grad_accum: int = 8,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    max_train_seq_len: int = 4096,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
    seed: int = 42,
    val_json_check_max_samples: int = 40,
    max_new_tokens: int = 192,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Train Stage 2B-1 LoRA adapter with pure PyTorch + `transformers` + `peft`."""
    if dry_run:
        return run_dry_run_validation(
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            output_dir=output_dir,
            max_train_seq_len=max_train_seq_len,
        )

    try:  # pragma: no cover - GPU runtime path
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Stage 2B-1 LoRA training requires `torch`, `transformers`, and `peft` "
            "(no `trl` or `bitsandbytes`). Use `--dry-run` on local CPU."
        ) from exc

    t_start = time.perf_counter()  # pragma: no cover
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_records = load_sft_jsonl(train_jsonl)
    val_records = load_sft_jsonl(val_jsonl)
    seed_info = assert_sft_splits_disjoint(train_records, val_records)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_samples = [
        build_masked_sft_example(
            tokenizer,
            rec["messages"],
            max_seq_len=max_train_seq_len,
            enable_thinking=False,
        )
        for rec in train_records
    ]
    val_samples = [
        {
            **build_masked_sft_example(
                tokenizer,
                rec["messages"],
                max_seq_len=max_train_seq_len,
                enable_thinking=False,
            ),
            "target_command": str(rec.get("command", "")),
        }
        for rec in val_records
    ]

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if use_cuda else torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
    ).to(device)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_target_modules),
    )
    model = get_peft_model(base_model, lora_cfg)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())

    steps_per_epoch = math.ceil(len(train_samples) / max(1, int(grad_accum)))
    total_opt_steps = max(1, steps_per_epoch * int(epochs))
    warmup_steps = int(round(total_opt_steps * float(warmup_ratio)))

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_warmup_lr_multiplier(step, warmup_steps, total_opt_steps),
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_path / "adapter"

    def _evaluate_val() -> dict[str, Any]:
        was_training = bool(model.training)
        model.eval()
        model.config.use_cache = False
        try:
            total_nll_sum = 0.0
            total_sup_tokens = 0
            with torch.inference_mode():
                for sample in val_samples:
                    input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
                    attn_mask = torch.tensor([sample["attention_mask"]], dtype=torch.long, device=device)
                    labels = torch.tensor([sample["labels"]], dtype=torch.long, device=device)
                    outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                    sup_toks = int(sample["completion_len"])
                    total_nll_sum += float(outputs.loss.item()) * sup_toks
                    total_sup_tokens += sup_toks
                    del outputs, input_ids, attn_mask, labels

            val_loss = total_nll_sum / max(1, total_sup_tokens)

            # Greedy JSON-validity & exact command-match check on val samples
            model.config.use_cache = True
            check_subset = (
                val_samples
                if val_json_check_max_samples <= 0 or len(val_samples) <= val_json_check_max_samples
                else val_samples[:val_json_check_max_samples]
            )
            json_valid = 0
            cmd_match = 0
            with torch.inference_mode():
                for sample in check_subset:
                    prefix_ids = sample["input_ids"][: int(sample["prompt_len"])]
                    if not prefix_ids:
                        enc = tokenizer(
                            sample["prefix_text"],
                            return_tensors="pt",
                            add_special_tokens=False,
                        )
                        in_ids = enc["input_ids"].to(device)
                        in_mask = enc.get("attention_mask")
                        if in_mask is not None:
                            in_mask = in_mask.to(device)
                        del enc
                    else:
                        in_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
                        in_mask = torch.ones_like(in_ids)
                    gen_kwargs: dict[str, Any] = {
                        "input_ids": in_ids,
                        "max_new_tokens": int(max_new_tokens),
                        "do_sample": False,
                        "use_cache": True,
                        "pad_token_id": tokenizer.pad_token_id,
                        "temperature": None,
                        "top_p": None,
                        "top_k": None,
                    }
                    if in_mask is not None:
                        gen_kwargs["attention_mask"] = in_mask
                    if tokenizer.eos_token_id is not None:
                        gen_kwargs["eos_token_id"] = tokenizer.eos_token_id

                    out_ids = model.generate(**gen_kwargs)
                    gen_text = tokenizer.decode(
                        out_ids[0, in_ids.shape[1] :],
                        skip_special_tokens=True,
                    ).strip()
                    act, parse_err, _reason = parse_policy_action_text(
                        gen_text,
                        available_commands=_ALL_AVAILABLE_COMMANDS,
                    )
                    if not parse_err:
                        json_valid += 1
                        if act.command.value == sample["target_command"]:
                            cmd_match += 1
                    del out_ids, in_ids, in_mask

            n_chk = max(1, len(check_subset))
            return {
                "val_loss": float(val_loss),
                "val_supervised_tokens": int(total_sup_tokens),
                "val_json_checked": len(check_subset),
                "val_json_valid_count": int(json_valid),
                "val_json_valid_rate": json_valid / n_chk,
                "val_command_match_rate": cmd_match / n_chk,
            }
        finally:
            model.config.use_cache = False
            if was_training:
                model.train()

    epoch_history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    rng = random.Random(seed)
    global_opt_step = 0

    for epoch_idx in range(1, int(epochs) + 1):
        t_ep = time.perf_counter()
        model.train()
        model.config.use_cache = False

        indices = list(range(len(train_samples)))
        rng.shuffle(indices)

        optimizer.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_sup_tokens = 0
        accum = max(1, int(grad_accum))

        for start in range(0, len(indices), accum):
            window = indices[start : start + accum]
            denom = float(len(window))
            for idx in window:
                sample = train_samples[idx]
                input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
                attn_mask = torch.tensor([sample["attention_mask"]], dtype=torch.long, device=device)
                labels = torch.tensor([sample["labels"]], dtype=torch.long, device=device)
                outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                raw_loss = outputs.loss
                (raw_loss / denom).backward()

                sup_toks = int(sample["completion_len"])
                ep_loss_sum += float(raw_loss.item()) * sup_toks
                ep_sup_tokens += sup_toks
                del outputs, raw_loss, input_ids, attn_mask, labels

            torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_opt_step += 1

        train_loss = ep_loss_sum / max(1, ep_sup_tokens)
        val_stats = _evaluate_val()
        ep_elapsed = max(0.0, time.perf_counter() - t_ep)

        is_best = val_stats["val_loss"] < best_val_loss
        if is_best:
            best_val_loss = val_stats["val_loss"]
            best_epoch = epoch_idx
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))

        ep_rec = {
            "epoch": epoch_idx,
            "global_opt_step": global_opt_step,
            "lr_end": float(scheduler.get_last_lr()[0]),
            "train_loss": float(train_loss),
            "train_supervised_tokens": int(ep_sup_tokens),
            **val_stats,
            "is_best": bool(is_best),
            "elapsed_seconds": ep_elapsed,
        }
        epoch_history.append(ep_rec)
        print(
            f"[Epoch {epoch_idx}/{epochs}] train_loss={train_loss:.4f} | "
            f"val_loss={val_stats['val_loss']:.4f} | "
            f"val_json_valid={val_stats['val_json_valid_rate']*100:.1f}% | "
            f"val_cmd_acc={val_stats['val_command_match_rate']*100:.1f}% | "
            f"{'BEST SAVED' if is_best else 'kept prev best'} ({ep_elapsed:.1f}s)",
            flush=True,
        )

    total_elapsed = max(0.0, time.perf_counter() - t_start)
    train_trunc_count = sum(1 for s in train_samples if s["truncated"])
    val_trunc_count = sum(1 for s in val_samples if s["truncated"])
    metrics: dict[str, Any] = {
        "mode": "lora_sft",
        "model": model_id,
        "adapter_dir": str(adapter_dir),
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "seed_disjointness": seed_info,
        "dataset_stats": {
            "train_examples": len(train_samples),
            "val_examples": len(val_samples),
            "train_truncated": int(train_trunc_count),
            "train_truncated_pct": (train_trunc_count / max(1, len(train_samples))) * 100.0,
            "val_truncated": int(val_trunc_count),
            "val_truncated_pct": (val_trunc_count / max(1, len(val_samples))) * 100.0,
            "train_max_seq_len_observed": max(len(s["input_ids"]) for s in train_samples),
            "val_max_seq_len_observed": max(len(s["input_ids"]) for s in val_samples),
        },
        "lora_config": {
            "r": int(lora_r),
            "alpha": int(lora_alpha),
            "dropout": float(lora_dropout),
            "target_modules": list(lora_target_modules),
            "trainable_params": int(trainable_count),
            "total_params": int(total_count),
            "trainable_pct": (trainable_count / max(1, total_count)) * 100.0,
        },
        "hyperparams": {
            "epochs": int(epochs),
            "lr": float(lr),
            "warmup_ratio": float(warmup_ratio),
            "grad_accum": int(grad_accum),
            "weight_decay": float(weight_decay),
            "max_grad_norm": float(max_grad_norm),
            "max_train_seq_len": int(max_train_seq_len),
            "seed": int(seed),
            "total_opt_steps": int(total_opt_steps),
            "warmup_steps": int(warmup_steps),
        },
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "epochs": epoch_history,
        "elapsed_seconds": total_elapsed,
        "contracts_sha256": _read_contracts_sha256(),
    }
    (out_path / "train_metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def parse_target_modules(raw: str) -> tuple[str, ...]:
    mods = tuple(m.strip() for m in raw.split(",") if m.strip())
    if not mods:
        raise argparse.ArgumentTypeError("--lora-target-modules must be non-empty")
    return mods


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2B-1 Pure PyTorch + Transformers + PEFT LoRA SFT Trainer (Zero trl/bitsandbytes)."
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("runs/stage2b1_sft_data/train_sft.jsonl"),
        help="Path to disjoint Oracle SFT train JSONL.",
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=Path("runs/stage2b1_sft_data/val_sft.jsonl"),
        help="Path to disjoint Oracle SFT validation JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/stage2b1_qwen3_4b_lora"),
        help="Output directory for best adapter/ and train_metrics.json.",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B", help="Base HuggingFace CausalLM ID.")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (default: 2).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak AdamW learning rate (default: 1e-4).")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="Cosine warmup fraction (default: 0.1).")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (default: 8).")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01).")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm (default: 1.0).")
    parser.add_argument(
        "--max-train-seq-len",
        type=int,
        default=4096,
        help="Maximum tokenized sequence length during SFT training (default: 4096).",
    )
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r (default: 16).")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (default: 32).")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout (default: 0.05).")
    parser.add_argument(
        "--lora-target-modules",
        type=parse_target_modules,
        default=DEFAULT_LORA_TARGET_MODULES,
        help="Comma-separated LoRA target linear projections.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--val-json-check-max-samples",
        type=int,
        default=40,
        help="Max val examples for greedy JSON-validity check per epoch (0 = all).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=192, help="Max new tokens during val greedy JSON check.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-safe validation of splits, disjointness, and assistant-only -100 label masking (no GPU/torch needed).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    metrics = train_stage2b1_lora(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        output_dir=args.output_dir,
        model_id=args.model,
        epochs=args.epochs,
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        grad_accum=args.grad_accum,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        max_train_seq_len=args.max_train_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        seed=args.seed,
        val_json_check_max_samples=args.val_json_check_max_samples,
        max_new_tokens=args.max_new_tokens,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        tc = metrics["train_check"]
        vc = metrics["val_check"]
        print(
            f"Stage 2B-1 SFT Dry-Run OK (assistant-only -100 masking verified)\n"
            f"  Train: {tc['num_examples']} examples, max_len={tc['max_seq_len_observed']}, "
            f"valid_json={tc['target_json_valid_rate']*100:.1f}%, trunc={tc['truncated_examples']}\n"
            f"  Val:   {vc['num_examples']} examples, max_len={vc['max_seq_len_observed']}, "
            f"valid_json={vc['target_json_valid_rate']*100:.1f}%, trunc={vc['truncated_examples']}"
        )
    else:
        print(
            f"Stage 2B-1 LoRA SFT Complete | best_epoch={metrics['best_epoch']} | "
            f"best_val_loss={metrics['best_val_loss']:.4f} | adapter={metrics['adapter_dir']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
