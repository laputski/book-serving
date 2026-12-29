"""Manifest of a weight directory: SHA-256 sums, sizes, a signature and the check."""
import hashlib
import hmac
import json
import tempfile
from pathlib import Path

Manifest = dict[str, dict[str, list[int | str]]]
# Files of Qwen3-8B-FP8, revision 220b46e3: two weight files and the ten others.
WEIGHTS, OTHERS = (4_953_240_624, 4_483_388_160), 15_968_428


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build(root: Path) -> Manifest:
    """Path, size and sum of every file. Links are refused: they lead out of the directory."""
    files: dict[str, list[int | str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symbolic link: {path.name}")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = [path.stat().st_size, sha256_of(path)]
    return {"files": files}


def encode(manifest: Manifest) -> bytes:
    """The same content always gives the same bytes."""
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def sign(payload: bytes, key: bytes) -> str:
    """A stand-in for a signature. The key is shared, so whoever verifies can also sign anything."""
    return hmac.new(key, payload, "sha256").hexdigest()


def verify(root: Path, payload: bytes, signature: str, key: bytes) -> list[str]:
    """An empty list means that the directory matches the signed manifest."""
    if not hmac.compare_digest(sign(payload, key), signature):
        return ["bad manifest signature"]
    wanted, found = json.loads(payload)["files"], build(root)["files"]
    return ([f"missing {name}" for name in sorted(wanted.keys() - found.keys())]
            + [f"extra {name}" for name in sorted(found.keys() - wanted.keys())]
            + [f"changed {name}" for name in sorted(wanted.keys() & found.keys())
               if wanted[name] != found[name]])


def demo(root: Path, key: bytes) -> None:
    (root / "config.json").write_text('{"model_type": "qwen3"}')
    (root / "model.safetensors").write_bytes(bytes(1_000))
    payload = encode(build(root))
    signature = sign(payload, key)
    assert verify(root, payload, signature, key) == []
    print("untouched directory: no findings")

    (root / "model.safetensors").write_bytes(bytes(999) + b"\x01")
    (root / "modeling_custom.py").write_text("# foreign code\n")
    (root / "config.json").unlink()
    findings = verify(root, payload, signature, key)
    assert len(findings) == 3
    print("altered directory:", "; ".join(findings))

    # The manifest is recomputed for the new files, but there is no key to sign it.
    findings = verify(root, encode(build(root)), signature, key)
    assert findings == ["bad manifest signature"]
    print("rewritten manifest:", findings[0])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        demo(Path(folder), key=b"example key, not a secret")
    total = sum(WEIGHTS) + OTHERS
    print(f"Qwen3-8B-FP8: {len(WEIGHTS) + 10} files, {total:,} bytes, {total / 1e9:.2f} GB, "
          f"of which weights {sum(WEIGHTS) / 2**30:.2f} GiB")
