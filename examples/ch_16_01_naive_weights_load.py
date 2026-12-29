"""Загружает файл весов и доверяет ему полностью."""
import pickle
import pickletools

JOURNAL: list[str] = []


def note(text: str) -> float:
    """Безобидная замена чужому коду: оставляет запись в журнале процесса."""
    JOURNAL.append(text)
    return 0.5


class Planted:
    """Вместо данных записывает в файл просьбу вызвать функцию."""

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return note, ("код из файла выполнен",)


def load_weights(data: bytes) -> dict[str, list[float]]:
    weights: dict[str, list[float]] = pickle.loads(data)
    return weights


def operations(data: bytes) -> list[str]:
    """Читает команды файла, ничего не исполняя."""
    return [op.name for op, _, _ in pickletools.genops(data)]


if __name__ == "__main__":
    clean = pickle.dumps({"layer.0": [0.5, 0.25]})
    altered = pickle.dumps({"layer.0": [Planted(), 0.25]})
    for name, data in (("исходный файл", clean), ("подменённый файл", altered)):
        JOURNAL.clear()
        print(f"{name}: вызовов в командах {operations(data).count('REDUCE')}, "
              f"веса {load_weights(data)}, журнал {JOURNAL}")
    JOURNAL.clear()
    assert load_weights(clean) == load_weights(altered) and len(JOURNAL) == 1
