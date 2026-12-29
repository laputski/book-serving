"""Ступенчатая установка пакета на изолированном узле и откат."""
import hashlib
import hmac
import io
import json
import os
import shutil
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path

KEY = b"example key, not a secret"          # имитация подписи, как в manifest_verify.py
Check = Callable[[Path], bool]
# Гигабайты: веса, образ vLLM для amd64 в сжатом виде, остальное принято с запасом.
SIZES = {"веса и токенизатор": 9.4526, "образ": 10.1510, "проверки и документы": 0.2}


class Refused(Exception):
    """Пакет не принят, действующая версия не изменилась."""


def sums_of(folder: Path) -> dict[str, str]:
    """Суммы всех файлов каталога. Большой файл читается частями."""
    sums = {}
    for path in folder.rglob("*"):
        if path.is_file():
            with path.open("rb") as file:
                sums[path.relative_to(folder).as_posix()] = hashlib.file_digest(file, "sha256").hexdigest()
    return sums


def pack(archive: Path, version: int, files: dict[str, bytes]) -> None:
    """Сторона с сетью: манифест и подпись идут первыми, затем файлы."""
    sums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest = json.dumps({"version": version, "files": sums}, sort_keys=True).encode()
    signature = hmac.new(KEY, manifest, "sha256").hexdigest().encode()
    with tarfile.open(archive, "w") as tar:
        for name, data in {"manifest.json": manifest, "manifest.sig": signature, **files}.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))


def read_manifest(folder: Path) -> tuple[int, dict[str, str]]:
    payload, signature = ((folder / name).read_bytes() for name in ("manifest.json", "manifest.sig"))
    if not hmac.compare_digest(hmac.new(KEY, payload, "sha256").hexdigest().encode(), signature):
        raise Refused("подпись неверна")
    manifest = json.loads(payload)
    return manifest["version"], manifest["files"]


class Site:
    """Узел завода: каталоги версий, ссылка current и номер последней принятой версии."""

    def __init__(self, root: Path) -> None:
        self.root, self.incoming = root, root / "incoming"
        self.state, self.link = root / "state.json", root / "current"

    def load(self) -> dict[str, int]:
        """Действующую версию называет сама ссылка, поэтому они не могут разойтись."""
        state: dict[str, int] = {"accepted": 0, "previous": 0}
        if self.state.exists():
            state = json.loads(self.state.read_text())
        return state | {"current": int(os.readlink(self.link)[1:]) if self.link.is_symlink() else 0}

    def point(self, **changes: int) -> None:
        """Переименование заменяет файл и ссылку целиком, промежуточного состояния нет."""
        state = self.load() | changes
        link, draft = self.root / "current.new", self.root / "state.new"
        draft.write_text(json.dumps(state))
        os.replace(draft, self.state)
        link.unlink(missing_ok=True)
        link.symlink_to(f"v{state['current']}")
        os.replace(link, self.link)

    def install(self, archive: Path, check: Check) -> None:
        shutil.rmtree(self.incoming, ignore_errors=True)
        with tarfile.open(archive) as tar:
            for name in ("manifest.json", "manifest.sig"):
                tar.extract(name, self.incoming, filter="data")
            version, sums = read_manifest(self.incoming)
            state = self.load()
            if version <= state["accepted"]:
                raise Refused(f"версия {version} не новее {state['accepted']}")
            tar.extractall(self.incoming, filter="data")    # путь за пределы каталога вызовет ошибку
        found = sums_of(self.incoming)
        del found["manifest.json"], found["manifest.sig"]
        if found != sums:
            raise Refused("файлы не совпадают с манифестом")
        if not check(self.incoming):
            raise Refused("проверка на узле не пройдена")
        os.rename(self.incoming, self.root / f"v{version}")
        self.point(accepted=version, current=version, previous=state["current"])
        for old in self.root.glob("v*"):
            if old.name not in (f"v{version}", f"v{state['current']}"):
                shutil.rmtree(old)

    def rollback(self) -> None:
        state = self.load()
        if not state["previous"]:
            raise Refused("предыдущей версии нет")
        self.point(current=state["previous"], previous=0)


def demo(root: Path) -> None:
    site = Site(root / "node")
    site.root.mkdir()

    def attempt(label: str, version: int, *, passes: bool = True, spoil: bool = False) -> None:
        archive = root / f"bundle-{version}.tar"
        pack(archive, version, {"model.safetensors": bytes([version]) * 600, "LICENSE": b"text"})
        if spoil:
            archive.write_bytes(archive.read_bytes().replace(bytes([version]) * 600, bytes(600)))
        try:
            site.install(archive, lambda folder: passes)
            result = "установлена"
        except Refused as error:
            result = f"отказ, {error}"
        state = site.load()
        print(f"{label}: {result}; действует {state['current']}, предыдущая {state['previous']}")
        assert (site.root / "current").resolve().name == f"v{state['current']}"

    attempt("версия 1", 1)
    attempt("версия 2", 2)
    attempt("версия 3, повреждена в пути", 3, spoil=True)
    attempt("версия 3, не прошла проверку", 3, passes=False)
    attempt("версия 3", 3)
    site.rollback()
    assert site.load() == {"accepted": 3, "current": 2, "previous": 0}
    print("откат: действует", site.load()["current"])
    attempt("повтор версии 1", 1)
    assert sorted(path.name for path in site.root.glob("v*")) == ["v2", "v3"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        demo(Path(folder))
    total = sum(SIZES.values())
    print("; ".join(f"{name} {size:.2f} ГБ" for name, size in SIZES.items()))
    print(f"пакет {total:.1f} ГБ, три версии на диске узла {3 * total:.1f} ГБ")
    for speed in (100, 400, 1_000):          # МБ/с, скорость носителя принята, а не измерена
        once = total * 1_000 / speed
        print(f"{speed} МБ/с: проход {once:.0f} с, три прохода, минут: {3 * once / 60:.1f}")
