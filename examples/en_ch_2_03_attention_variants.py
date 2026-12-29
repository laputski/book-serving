"""How many values a model stores under different attention architectures."""
from dataclasses import dataclass
from typing import Any

KIB, GIB = 2**10, 2**30


@dataclass(frozen=True)
class Group:
    """Layers whose caches have the same shape."""
    layers: int
    elements: int                     # values per token in one layer
    window: int | None = None         # how many recent tokens are kept, None keeps all


def groups(config: dict[str, Any]) -> list[Group]:
    """Turn the fields of config.json into groups of layers."""
    layers = config["num_hidden_layers"]
    if "kv_lora_rank" in config:                         # MLA; DSA adds an index key
        latent = config["kv_lora_rank"] + config["qk_rope_head_dim"] + config.get("index_head_dim", 0)
        return [Group(layers, latent)]
    head = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    elements = 2 * config["num_key_value_heads"] * head
    if "full_attention_interval" in config:              # the other layers keep a state of constant size
        return [Group(layers // config["full_attention_interval"], elements)]
    sliding = config.get("layer_types", []).count("sliding_attention")
    if not sliding:
        return [Group(layers, elements)]
    full = 2 * config.get("num_global_key_value_heads", config["num_key_value_heads"]) * config.get("global_head_dim", head)
    return [Group(layers - sliding, full), Group(sliding, elements, config["sliding_window"])]


def elements_stored(parts: list[Group], tokens: int) -> int:
    return sum(g.layers * g.elements * min(tokens, g.window or tokens) for g in parts)


CONFIGS: dict[str, dict[str, Any]] = {
    "Qwen3 8B": {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128},
    "Gemma 4 31B": {"num_hidden_layers": 60, "num_key_value_heads": 16, "head_dim": 256,
                    "num_global_key_value_heads": 4, "global_head_dim": 512, "sliding_window": 1024,
                    "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 10},
    "DeepSeek V3": {"num_hidden_layers": 61, "kv_lora_rank": 512, "qk_rope_head_dim": 64},
    "DeepSeek V3.2": {"num_hidden_layers": 61, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": 128},
    "Qwen3-Next 80B": {"num_hidden_layers": 48, "num_key_value_heads": 2, "head_dim": 256, "full_attention_interval": 4},
}

if __name__ == "__main__":
    size = {}
    for name, config in CONFIGS.items():
        parts = groups(config)
        short, size[name] = (elements_stored(parts, n) * 2 / GIB for n in (3_500, 32_768))
        last = (elements_stored(parts, 32_768) - elements_stored(parts, 32_767)) * 2 / KIB
        print(f"{name}: first token {elements_stored(parts, 1) * 2 / KIB:g} KiB, "
              f"token 32,768 adds {last:g} KiB; "
              f"total {short:.2f} GiB for 3,500 tokens and {size[name]:.2f} GiB for 32,768")
    assert size["Gemma 4 31B"] < size["Qwen3 8B"]        # the model is four times larger and its cache is smaller
