"""Сколько значений хранит модель при разных архитектурах внимания."""
from dataclasses import dataclass
from typing import Any

KIB, GIB = 2**10, 2**30


@dataclass(frozen=True)
class Group:
    """Слои с одинаковым кэшем."""
    layers: int
    elements: int                     # значений на токен в одном слое
    window: int | None = None         # сколько последних токенов хранится, None хранит все


def groups(config: dict[str, Any]) -> list[Group]:
    """Разобрать поля config.json на группы слоёв."""
    layers = config["num_hidden_layers"]
    if "kv_lora_rank" in config:                         # MLA, при DSA добавляется ключ индекса
        latent = config["kv_lora_rank"] + config["qk_rope_head_dim"] + config.get("index_head_dim", 0)
        return [Group(layers, latent)]
    head = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    elements = 2 * config["num_key_value_heads"] * head
    if "full_attention_interval" in config:              # остальные слои хранят состояние постоянного размера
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
        print(f"{name}: первый токен {elements_stored(parts, 1) * 2 / KIB:g} КиБ, "
              f"токен 32 768 добавляет {last:g} КиБ; "
              f"всего {short:.2f} ГиБ на 3 500 токенов и {size[name]:.2f} ГиБ на 32 768")
    assert size["Gemma 4 31B"] < size["Qwen3 8B"]        # модель вчетверо больше, а кэш меньше
