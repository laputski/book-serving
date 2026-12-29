"""What every measurement script shares: the record format and the checksum of a file."""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import platform
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "measurements"


def sha256(path: pathlib.Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def accelerator() -> str:
    """The name of the Apple chip with the number of GPU cores and the size of the unified memory."""
    def sysctl(name: str) -> str:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    displays = json.loads(subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"],
                                         capture_output=True, text=True, check=True).stdout)
    cores = next(d["sppci_cores"] for d in displays["SPDisplaysDataType"] if "sppci_cores" in d)
    return f"{sysctl('machdep.cpu.brand_string')}, {cores} GPU cores, {int(sysctl('hw.memsize')) // 2**30} GiB unified memory"


def record(name: str, body: dict) -> pathlib.Path:
    """Write data/measurements/<name>.json; ``body`` holds everything except the machine and the date."""
    full = {"id": name, "date": datetime.date.today().isoformat(), "accelerator": accelerator(),
            "os": f"macOS {platform.mac_ver()[0]}", **body}
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(full, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path
