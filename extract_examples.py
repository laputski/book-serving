#!/usr/bin/env python3
"""Extract the book's listings into separate files for tool verification.

Reads the assembled page (serving-advanced.html by default, or the path given
as the first argument) and writes one file per listing into the output
directory (examples/ by default, or the second argument), keeping the
extension of the listing: .py, .yaml or .sh. Only Python listings are ever
executed; one whose figure carries data-run="no" is extracted but excluded.
The decision is recorded in <out>/manifest.json.
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "tools"))
from bookdom import read  # noqa: E402

SUFFIXES = (".py", ".yaml", ".sh")


def extract(text: str, out: pathlib.Path) -> dict[str, bool]:
    """Write the listings of ``text`` into ``out``; return the run manifest."""
    out.mkdir(exist_ok=True, parents=True)
    for old in out.iterdir():
        if old.suffix in SUFFIXES:
            old.unlink()
    manifest: dict[str, bool] = {}
    for locale in read(text):
        for chapter in locale.chapters:
            for n, listing in enumerate(chapter.listings, 1):
                path = pathlib.PurePath(listing.file or "listing.py")
                if path.suffix not in SUFFIXES:
                    raise SystemExit(f"{chapter.id}: listing `{listing.file}` must end in one of {SUFFIXES}")
                stem = re.sub(r"[^a-z0-9_]", "_", path.stem.lower())
                prefix = "en_" if locale.code == "en" else ""
                name = f"{prefix}{chapter.id.replace('-', '_')}_{n:02d}_{stem}{path.suffix}"
                (out / name).write_text(listing.code + "\n", encoding="utf-8")
                if path.suffix == ".py":
                    manifest[name] = listing.attrs.get("data-run") != "no"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "serving-advanced.html")
    out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "examples")
    manifest = extract(src.read_text(encoding="utf-8"), out)
    configs = sum(1 for p in out.iterdir() if p.suffix in (".yaml", ".sh"))
    print(f"listings extracted: {len(manifest)} Python ({sum(manifest.values())} runnable), {configs} configurations")


if __name__ == "__main__":
    main()
