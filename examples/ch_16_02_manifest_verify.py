"""Манифест каталога с весами: суммы SHA-256, размеры, подпись и проверка."""
import hashlib
import hmac
import json
import tempfile
from pathlib import Path

Manifest = dict[str, dict[str, list[int | str]]]
# Файлы Qwen3-8B-FP8, ревизия 220b46e3: два файла весов и десять остальных.
WEIGHTS, OTHERS = (4_953_240_624, 4_483_388_160), 15_968_428


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build(root: Path) -> Manifest:
    """Путь, размер и сумма каждого файла. Ссылки запрещены: они выводят за пределы каталога."""
    files: dict[str, list[int | str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"символическая ссылка: {path.name}")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = [path.stat().st_size, sha256_of(path)]
    return {"files": files}


def encode(manifest: Manifest) -> bytes:
    """Одинаковое содержание всегда даёт одинаковые байты."""
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def sign(payload: bytes, key: bytes) -> str:
    """Имитация подписи. Ключ общий, поэтому проверяющий сам может подписать что угодно."""
    return hmac.new(key, payload, "sha256").hexdigest()


def verify(root: Path, payload: bytes, signature: str, key: bytes) -> list[str]:
    """Пустой список означает, что каталог совпадает с подписанным манифестом."""
    if not hmac.compare_digest(sign(payload, key), signature):
        return ["подпись манифеста неверна"]
    wanted, found = json.loads(payload)["files"], build(root)["files"]
    return ([f"нет файла {name}" for name in sorted(wanted.keys() - found.keys())]
            + [f"лишний файл {name}" for name in sorted(found.keys() - wanted.keys())]
            + [f"изменён {name}" for name in sorted(wanted.keys() & found.keys())
               if wanted[name] != found[name]])


def demo(root: Path, key: bytes) -> None:
    (root / "config.json").write_text('{"model_type": "qwen3"}')
    (root / "model.safetensors").write_bytes(bytes(1_000))
    payload = encode(build(root))
    signature = sign(payload, key)
    assert verify(root, payload, signature, key) == []
    print("нетронутый каталог: замечаний нет")

    (root / "model.safetensors").write_bytes(bytes(999) + b"\x01")
    (root / "modeling_custom.py").write_text("# чужой код\n")
    (root / "config.json").unlink()
    findings = verify(root, payload, signature, key)
    assert len(findings) == 3
    print("изменённый каталог:", "; ".join(findings))

    # Манифест пересчитан под новые файлы, но подписать его нечем.
    findings = verify(root, encode(build(root)), signature, key)
    assert findings == ["подпись манифеста неверна"]
    print("переписанный манифест:", findings[0])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        demo(Path(folder), key=b"example key, not a secret")
    total = sum(WEIGHTS) + OTHERS
    print(f"Qwen3-8B-FP8: {len(WEIGHTS) + 10} файлов, {total:,} байт, {total / 1e9:.2f} ГБ, "
          f"из них веса {sum(WEIGHTS) / 2**30:.2f} ГиБ")
