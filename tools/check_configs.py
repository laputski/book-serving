#!/usr/bin/env python3
"""Validate the YAML and shell listings of the book without running them.

YAML: the document parses, no mapping repeats a key, and every document that
declares apiVersion and kind satisfies the JSON schema of that kind in
schemas/ (Kubernetes, InferencePool, LeaderWorkerSet, KEDA; the schemas are
strict, so a misspelt field is an error). A document without apiVersion needs
a schema registered in schemas/index.json under the name of the listing.
Shell: `sh -n` accepts the script. No network and no cluster are involved.

Usage: tools/check_configs.py [page.html]
Exit codes: 0 — valid; 12 — violations, report on stdout.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import jsonschema
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bookdom import read  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCHEMAS = ROOT / "schemas"


class StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects a repeated key instead of keeping the last value."""


def _mapping(loader: StrictLoader, node: yaml.MappingNode) -> dict:
    seen: set[str] = set()
    for key_node, _ in node.value:
        key = str(loader.construct_object(key_node))
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"key {key!r} is repeated", key_node.start_mark)
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def schema_for(name: str, document: dict, index: dict) -> dict | None:
    key = f"{document['apiVersion']}/{document['kind']}" if "apiVersion" in document and "kind" in document else name
    return json.loads((SCHEMAS / index[key]["file"]).read_text(encoding="utf-8")) if key in index else None


def yaml_problems(name: str, text: str, index: dict) -> list[str]:
    try:
        documents = [d for d in yaml.load_all(text, StrictLoader) if d is not None]
    except yaml.YAMLError as err:
        return ["YAML: " + " ".join(str(err).split())]
    if not documents:
        return ["the listing holds no YAML document"]
    out = []
    for document in documents:
        if not isinstance(document, dict):
            out.append("a document must be a mapping")
            continue
        schema = schema_for(name, document, index)
        if schema is None:
            out.append(f"no schema for {document.get('apiVersion')}/{document.get('kind')} or for the file name")
            continue
        for error in jsonschema.Draft202012Validator(schema).iter_errors(document):
            where = "/".join(map(str, error.absolute_path)) or "the document"
            out.append(f"{document.get('kind', name)}, {where}: {error.message[:200]}")
    return out


def shell_problems(text: str) -> list[str]:
    proc = subprocess.run(["sh", "-n"], input=text, capture_output=True, text=True)
    return [f"shell: {proc.stderr.strip()}"] if proc.returncode else []


def check(page: str, index: dict | None = None) -> tuple[int, list[str]]:
    index = index if index is not None else json.loads((SCHEMAS / "index.json").read_text(encoding="utf-8"))
    count, report = 0, []
    for locale in read(page):
        for chapter in locale.chapters:
            for listing in chapter.listings:
                if listing.file.endswith(".yaml"):
                    problems = yaml_problems(listing.file, listing.code, index)
                elif listing.file.endswith(".sh"):
                    problems = shell_problems(listing.code)
                else:
                    continue
                if listing.attrs.get("data-run") != "no":
                    problems.append('the listing is not marked data-run="no"')
                count += 1
                report += [f"- {locale.code} {chapter.id} {listing.file}: {p}" for p in problems]
    return count, report


def main() -> int:
    page = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "serving-advanced.html")
    count, report = check(page.read_text(encoding="utf-8"))
    if not report:
        print(f"configurations: ok ({count} listings)")
        return 0
    print("## Invalid configuration listings\n")
    print("\n".join(report))
    return 12


if __name__ == "__main__":
    sys.exit(main())
