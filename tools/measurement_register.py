"""The register of measurements (appendix F), generated from data/measurements/*.json."""
from __future__ import annotations

import html
import json
import pathlib

LABELS = {
    "ru": {"date": "Дата", "model": "Модель", "server": "Сервер", "accelerator": "Ускоритель", "os": "Операционная система",
           "config": "Конфигурация", "load": "Профиль нагрузки", "script": "Скрипт", "raw": "Сырые результаты", "measurement": "Замер"},
    "en": {"date": "Date", "model": "Model", "server": "Server", "accelerator": "Accelerator", "os": "Operating system",
           "config": "Configuration", "load": "Load profile", "script": "Script", "raw": "Raw results", "measurement": "Measurement"},
}
REPOSITORY = "https://github.com/laputski/book-serving/blob/main/"


def entry(m: dict, loc: str) -> str:
    t = LABELS[loc]
    e = html.escape

    def link(path: str) -> str:
        return f'<a href="{REPOSITORY}{path}" target="_blank" rel="noreferrer"><code>{e(path)}</code></a>'
    models = "; ".join(f"{e(x['name'])}, {e(x['file'])}, sha256 <code>{x['sha256'][:16]}…</code>" for x in m["model"])
    rows = [(t["date"], m["date"]), (t["model"], models), (t["server"], e(f"{m['server']['name']} {m['server']['version']}")),
            (t["accelerator"], e(m["accelerator"])), (t["os"], e(m["os"])), (t["config"], f"<code>{e(m['config'])}</code>"),
            (t["load"], e(m["load_profile"][loc])), (t["script"], link(m["script"])),
            (t["raw"], link(f"data/measurements/{m['id']}.json"))]
    body = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    number = m["id"].removeprefix("m")
    return (f'<div class="mrec" id="measurement-{m["id"]}"><p class="eyebrow">{t["measurement"]} {number}</p>'
            f'<h4>{e(m["title"][loc])}</h4><dl>{body}</dl></div>')


def register(directory: pathlib.Path, loc: str) -> str:
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))]
    return "\n".join(entry(m, loc) for m in records)
