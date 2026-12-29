"""Staged installation of a bundle on an isolated node, and rollback."""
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

KEY = b"example key, not a secret"          # a stand-in for a signature, as in manifest_verify.py
Check = Callable[[Path], bool]
# Gigabytes: weights, the compressed vLLM image for amd64, an allowance for the rest.
SIZES = {"weights and tokeniser": 9.4526, "image": 10.1510, "checks and documents": 0.2}


class Refused(Exception):
    """The bundle is not accepted, the running version is unchanged."""


def sums_of(folder: Path) -> dict[str, str]:
    """Sums of all files of a directory. A large file is read in parts."""
    sums = {}
    for path in folder.rglob("*"):
        if path.is_file():
            with path.open("rb") as file:
                sums[path.relative_to(folder).as_posix()] = hashlib.file_digest(file, "sha256").hexdigest()
    return sums


def pack(archive: Path, version: int, files: dict[str, bytes]) -> None:
    """The connected side: the manifest and the signature go first, then the files."""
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
        raise Refused("bad signature")
    manifest = json.loads(payload)
    return manifest["version"], manifest["files"]


class Site:
    """A plant node: version directories, the link current and the number of the last accepted version."""

    def __init__(self, root: Path) -> None:
        self.root, self.incoming = root, root / "incoming"
        self.state, self.link = root / "state.json", root / "current"

    def load(self) -> dict[str, int]:
        """The link itself names the current version, so the two cannot disagree."""
        state: dict[str, int] = {"accepted": 0, "previous": 0}
        if self.state.exists():
            state = json.loads(self.state.read_text())
        return state | {"current": int(os.readlink(self.link)[1:]) if self.link.is_symlink() else 0}

    def point(self, **changes: int) -> None:
        """Renaming replaces a file or a link as a whole, with nothing in between."""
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
                raise Refused(f"version {version} is not newer than {state['accepted']}")
            tar.extractall(self.incoming, filter="data")    # a path outside is an error
        found = sums_of(self.incoming)
        del found["manifest.json"], found["manifest.sig"]
        if found != sums:
            raise Refused("files do not match the manifest")
        if not check(self.incoming):
            raise Refused("the check on the node failed")
        os.rename(self.incoming, self.root / f"v{version}")
        self.point(accepted=version, current=version, previous=state["current"])
        for old in self.root.glob("v*"):
            if old.name not in (f"v{version}", f"v{state['current']}"):
                shutil.rmtree(old)

    def rollback(self) -> None:
        state = self.load()
        if not state["previous"]:
            raise Refused("there is no previous version")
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
            result = "installed"
        except Refused as error:
            result = f"refused, {error}"
        state = site.load()
        print(f"{label}: {result}; current {state['current']}, previous {state['previous']}")
        assert (site.root / "current").resolve().name == f"v{state['current']}"

    attempt("version 1", 1)
    attempt("version 2", 2)
    attempt("version 3, damaged on the way", 3, spoil=True)
    attempt("version 3, fails the check", 3, passes=False)
    attempt("version 3", 3)
    site.rollback()
    assert site.load() == {"accepted": 3, "current": 2, "previous": 0}
    print("rollback: current", site.load()["current"])
    attempt("version 1 again", 1)
    assert sorted(path.name for path in site.root.glob("v*")) == ["v2", "v3"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        demo(Path(folder))
    total = sum(SIZES.values())
    print("; ".join(f"{name} {size:.2f} GB" for name, size in SIZES.items()))
    print(f"bundle {total:.1f} GB, three versions on the disk of the node {3 * total:.1f} GB")
    for speed in (100, 400, 1_000):          # MB/s, the speed of the drive is assumed, not measured
        once = total * 1_000 / speed
        print(f"{speed} MB/s: one pass {once:.0f} s, three passes, minutes: {3 * once / 60:.1f}")
