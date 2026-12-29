"""Licence register: model, use, decision and conditions."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Use:
    name: str
    passed_on: bool = False                 # another party receives a copy of the weights
    hosted: bool = False                    # outside customers use the model
    modified: bool = False                  # the weights are changed: quantisation, fine-tuning
    military: bool = False
    users: int = 0                          # active users per month
    revenue: int = 0                        # revenue per month, US dollars


def apache(use: Use) -> list[str]:
    if not use.passed_on:
        return []
    return ["licence text", "attribution"] + ["notice of changes"] * use.modified


def mit(use: Use) -> list[str]:
    return ["licence text"] if use.passed_on else []


def kimi(use: Use) -> list[str]:
    large = use.users > 100_000_000 or use.revenue > 20_000_000
    return mit(use) + ["the name Kimi K2.5 in the interface"] * (use.hosted and large)


def deepseek(use: Use) -> list[str] | None:
    if use.military:
        return None                         # Attachment A excludes military use
    if not (use.passed_on or use.hosted):
        return ["restrictions of Attachment A"]
    return ["restrictions of Attachment A in the contract", *apache(Use("", True, modified=use.modified))]


RULES = {"Apache 2.0": apache, "MIT": mit, "Modified MIT": kimi, "DeepSeek": deepseek}
# Model, licence and whether the pinned revision holds a LICENSE file.
MODELS = {
    "Qwen3 8B": ("Apache 2.0", True), "Qwen3 32B": ("Apache 2.0", True),
    "Qwen3 30B-A3B": ("Apache 2.0", True), "Qwen3-Next 80B-A3B": ("Apache 2.0", True),
    "Mistral Small 3.2 24B": ("Apache 2.0", False), "Gemma 4 31B": ("Apache 2.0", False),
    "gpt-oss-20b": ("Apache 2.0", True), "gpt-oss-120b": ("Apache 2.0", True),
    "DeepSeek V3": ("DeepSeek", True), "DeepSeek V3.2": ("MIT", True),
    "GLM-5": ("MIT", False), "Kimi K2.5": ("Modified MIT", True),
}


def decide(model: str, use: Use) -> tuple[str, list[str]]:
    """A model whose licence has not been read is refused."""
    licence, has_file = MODELS.get(model, ("", False))
    if licence not in RULES:
        return "refused", ["licence not read"]
    conditions = RULES[licence](use)
    if conditions is None:
        return "refused", ["use excluded"]
    return "allowed", conditions + ["archive the model card"] * (not has_file)


USES = [
    Use("assistant in own plants"),
    Use("quantised copy for a contractor", passed_on=True, modified=True),
    Use("customer service, revenue 25 million", hosted=True, revenue=25_000_000),
    Use("military order", military=True),
]

if __name__ == "__main__":
    for use in USES:
        print(f"{use.name}:")
        groups: dict[str, list[str]] = {}
        for model in MODELS:
            verdict, conditions = decide(model, use)
            groups.setdefault(f"{verdict}: {', '.join(conditions) or 'no conditions'}", []).append(model)
        for answer, models in groups.items():
            print(f"  {answer} ({len(models)}): {', '.join(models)}")
    assert decide("Qwen3 8B", USES[0]) == ("allowed", [])
    assert decide("DeepSeek V3", USES[3])[0] == decide("unknown", USES[0])[0] == "refused"
    assert len(decide("Kimi K2.5", USES[2])[1]) == 1 and decide("DeepSeek V3.2", USES[2])[1] == []
