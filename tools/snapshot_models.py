#!/usr/bin/env python3
"""Snapshot the shapes of open-weights models for the memory calculator.

Run by hand; needs the network. For every model the tool reads config.json
and the safetensors metadata of the Hugging Face repository at the current
revision and writes data/models.json: the fields that determine the size of
the weights and of the KV cache, the licence, and the exact revision, so that
each number can be traced. Only repositories that answer without a login are
listed. tools/check_calculator.py verifies the calculator against the file.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import sys

from fetch_sources import fetch_text

ROOT = pathlib.Path(__file__).resolve().parent.parent
HUB = "https://huggingface.co/"
MODELS = {
    "Qwen/Qwen3-8B": "Qwen3 8B",
    "Qwen/Qwen3-32B": "Qwen3 32B",
    "Qwen/Qwen3-30B-A3B": "Qwen3 30B-A3B",
    "Qwen/Qwen3-Next-80B-A3B-Instruct": "Qwen3-Next 80B-A3B",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "Mistral Small 3.2 24B",
    "google/gemma-4-31B-it": "Gemma 4 31B",
    "openai/gpt-oss-20b": "gpt-oss-20b",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "deepseek-ai/DeepSeek-V3": "DeepSeek V3",
    "deepseek-ai/DeepSeek-V3.2": "DeepSeek V3.2",
    "zai-org/GLM-5": "GLM-5",
    "moonshotai/Kimi-K2.5": "Kimi K2.5",
}
# The model card of DeepSeek V3 states the licence outside the metadata.
LICENCES = {"deepseek-ai/DeepSeek-V3": "DeepSeek Model License", "moonshotai/Kimi-K2.5": "Modified MIT"}


# The fields of config.json that determine the cache; the calculator and the
# listing attention_variants.py of chapter 2 derive the rest from them.
FIELDS = ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_size", "kv_lora_rank",
          "qk_rope_head_dim", "index_head_dim", "full_attention_interval", "num_global_key_value_heads", "global_head_dim",
          "sliding_window", "layer_types")


# Repositories that hold a multi-token prediction layer without naming it in config.json.
UNNAMED_MTP = {"Qwen/Qwen3-Next-80B-A3B-Instruct": 1}


def active(repo: str, config: dict, total: int) -> int:
    """Parameters read to generate one token, an upper estimate.

    The input embedding is a lookup of one row, so it is left out unless the
    output layer shares it. A mixture-of-experts layer reads only the experts
    it selects. The prediction layers of MTP count as if they were in use.
    """
    if not config.get("tie_word_embeddings"):
        total -= config["vocab_size"] * config["hidden_size"]
    experts = next((config[k] for k in ("num_experts", "n_routed_experts", "num_local_experts") if config.get(k)), 0)
    if not experts:
        return total
    width = config.get("moe_intermediate_size") or config["intermediate_size"]
    extra = config.get("num_nextn_predict_layers") or UNNAMED_MTP.get(repo, 0)
    layers = config["num_hidden_layers"] - config.get("first_k_dense_replace", 0) + extra
    idle = experts - config["num_experts_per_tok"]
    return total - layers * idle * 3 * config["hidden_size"] * width


def snapshot(repo: str, name: str) -> dict:
    meta = json.loads(fetch_text(f"{HUB}api/models/{repo}"))
    config = json.loads(fetch_text(f"{HUB}{repo}/resolve/{meta['sha']}/config.json"))
    config = config.get("text_config", config)
    total = meta["safetensors"]["total"]
    kept = {k: config[k] for k in FIELDS if config.get(k)}
    if "sliding_attention" not in kept.get("layer_types", []):
        kept.pop("layer_types", None)
        kept.pop("sliding_window", None)
    return {"id": repo, "name": name, "parameters": total, "active": active(repo, config, total), "config": kept,
            "context": config["max_position_embeddings"], "revision": meta["sha"],
            "licence": LICENCES.get(repo) or (meta.get("cardData") or {}).get("license")}


def main() -> int:
    models = [snapshot(repo, name) for repo, name in MODELS.items()]
    data = {"_comment": "Written by tools/snapshot_models.py; the source of each entry is https://huggingface.co/<id>/tree/<revision>.",
            "read_at": datetime.date.today().isoformat(), "models": models}
    (ROOT / "data" / "models.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    for m in models:
        print(f"{m['name']}: {m['parameters'] / 1e9:.1f} B, active {m['active'] / 1e9:.1f} B, {m['licence']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
