"""Loads a weight file and trusts it completely."""
import pickle
import pickletools

JOURNAL: list[str] = []


def note(text: str) -> float:
    """A harmless stand-in for foreign code: it leaves a line in the journal of the process."""
    JOURNAL.append(text)
    return 0.5


class Planted:
    """Writes a request to call a function into the file instead of data."""

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return note, ("code from the file has run",)


def load_weights(data: bytes) -> dict[str, list[float]]:
    weights: dict[str, list[float]] = pickle.loads(data)
    return weights


def operations(data: bytes) -> list[str]:
    """Reads the instructions of the file without running anything."""
    return [op.name for op, _, _ in pickletools.genops(data)]


if __name__ == "__main__":
    clean = pickle.dumps({"layer.0": [0.5, 0.25]})
    altered = pickle.dumps({"layer.0": [Planted(), 0.25]})
    for name, data in (("original file", clean), ("altered file", altered)):
        JOURNAL.clear()
        print(f"{name}: calls among the instructions {operations(data).count('REDUCE')}, "
              f"weights {load_weights(data)}, journal {JOURNAL}")
    JOURNAL.clear()
    assert load_weights(clean) == load_weights(altered) and len(JOURNAL) == 1
