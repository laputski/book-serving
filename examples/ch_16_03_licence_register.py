"""Реестр лицензий: модель, вид использования, решение и условия."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Use:
    name: str
    passed_on: bool = False                 # копию весов получает другое лицо
    hosted: bool = False                    # моделью пользуются внешние клиенты
    modified: bool = False                  # веса изменены: квантизация, дообучение
    military: bool = False
    users: int = 0                          # активных пользователей в месяц
    revenue: int = 0                        # выручка в месяц, доллары США


def apache(use: Use) -> list[str]:
    if not use.passed_on:
        return []
    return ["текст лицензии", "указания авторства"] + ["пометка об изменениях"] * use.modified


def mit(use: Use) -> list[str]:
    return ["текст лицензии"] if use.passed_on else []


def kimi(use: Use) -> list[str]:
    large = use.users > 100_000_000 or use.revenue > 20_000_000
    return mit(use) + ["имя Kimi K2.5 в интерфейсе"] * (use.hosted and large)


def deepseek(use: Use) -> list[str] | None:
    if use.military:
        return None                         # приложение A исключает военное применение
    if not (use.passed_on or use.hosted):
        return ["ограничения приложения A"]
    return ["ограничения приложения A в договоре", *apache(Use("", True, modified=use.modified))]


RULES = {"Apache 2.0": apache, "MIT": mit, "Modified MIT": kimi, "DeepSeek": deepseek}
# Модель, лицензия и наличие файла LICENSE в закреплённой ревизии.
MODELS = {
    "Qwen3 8B": ("Apache 2.0", True), "Qwen3 32B": ("Apache 2.0", True),
    "Qwen3 30B-A3B": ("Apache 2.0", True), "Qwen3-Next 80B-A3B": ("Apache 2.0", True),
    "Mistral Small 3.2 24B": ("Apache 2.0", False), "Gemma 4 31B": ("Apache 2.0", False),
    "gpt-oss-20b": ("Apache 2.0", True), "gpt-oss-120b": ("Apache 2.0", True),
    "DeepSeek V3": ("DeepSeek", True), "DeepSeek V3.2": ("MIT", True),
    "GLM-5": ("MIT", False), "Kimi K2.5": ("Modified MIT", True),
}


def decide(model: str, use: Use) -> tuple[str, list[str]]:
    """Модель без прочитанной лицензии отклоняется."""
    licence, has_file = MODELS.get(model, ("", False))
    if licence not in RULES:
        return "отказ", ["лицензия не прочитана"]
    conditions = RULES[licence](use)
    if conditions is None:
        return "отказ", ["вид использования запрещён"]
    return "можно", conditions + ["сохранить описание модели"] * (not has_file)


USES = [
    Use("помощник на своих заводах"),
    Use("квантизованная копия подрядчику", passed_on=True, modified=True),
    Use("сервис для клиентов, выручка 25 млн", hosted=True, revenue=25_000_000),
    Use("военный заказ", military=True),
]

if __name__ == "__main__":
    for use in USES:
        print(f"{use.name}:")
        groups: dict[str, list[str]] = {}
        for model in MODELS:
            verdict, conditions = decide(model, use)
            groups.setdefault(f"{verdict}: {', '.join(conditions) or 'без условий'}", []).append(model)
        for answer, models in groups.items():
            print(f"  {answer} ({len(models)}): {', '.join(models)}")
    assert decide("Qwen3 8B", USES[0]) == ("можно", [])
    assert decide("DeepSeek V3", USES[3])[0] == decide("неизвестная", USES[0])[0] == "отказ"
    assert len(decide("Kimi K2.5", USES[2])[1]) == 1 and decide("DeepSeek V3.2", USES[2])[1] == []
