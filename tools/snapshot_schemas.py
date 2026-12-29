#!/usr/bin/env python3
"""Snapshot the JSON schemas against which the book's manifests are validated.

Run by hand when a pinned version changes; needs the network. Sources: the
OpenAPI v3 documents of Kubernetes and the CustomResourceDefinitions of the
projects the book uses, all under Apache-2.0 at a fixed tag. Each schema is
made strict: an object with declared properties accepts no others, so that a
misspelt field is an error, as it is for the API server in strict mode.
Descriptions are dropped to keep the files small. The provenance of every
file is written to schemas/index.json. A schema written by hand from the source
code of a project carries "by_hand" there and is kept as it is.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import sys

import yaml
from fetch_sources import fetch_text

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "schemas"
RAW = "https://raw.githubusercontent.com/"
K8S = RAW + "kubernetes/kubernetes/v1.38.0/api/openapi-spec/v3/"
KINDS = {
    "api__v1_openapi.json": ["Service", "ConfigMap", "Secret", "PersistentVolumeClaim", "Pod", "Namespace"],
    "apis__apps__v1_openapi.json": ["Deployment", "StatefulSet", "DaemonSet"],
    "apis__batch__v1_openapi.json": ["Job"],
    "apis__networking.k8s.io__v1_openapi.json": ["NetworkPolicy"],
    "apis__policy__v1_openapi.json": ["PodDisruptionBudget"],
    "apis__resource.k8s.io__v1_openapi.json": ["DeviceClass", "ResourceClaim", "ResourceClaimTemplate"],
}
CRDS = [
    RAW + "kubernetes-sigs/lws/v1.1.0/config/crd/bases/leaderworkerset.x-k8s.io_leaderworkersets.yaml",
    RAW + "kubernetes-sigs/gateway-api-inference-extension/v1.6.2/config/crd/bases/inference.networking.k8s.io_inferencepools.yaml",
    RAW + "kedacore/keda/v2.21.2/config/crd/bases/keda.sh_scaledobjects.yaml",
    RAW + "kubernetes-sigs/gateway-api/v1.7.1/config/crd/standard/gateway.networking.k8s.io_httproutes.yaml",
    RAW + "prometheus-operator/prometheus-operator/v0.96.0/example/prometheus-operator-crd/monitoring.coreos.com_prometheusrules.yaml",
]
DROPPED = {"description", "default", "example", "externalDocs", "format"}


def strict(node: object, *, names: bool = False) -> object:
    """A copy without prose, where objects with declared properties are closed.

    ``names`` is true inside a ``properties`` mapping, whose keys are field
    names: a field called "description" must survive.
    """
    if isinstance(node, list):
        return [strict(item) for item in node]
    if not isinstance(node, dict):
        return node
    if names:
        return {key: strict(value) for key, value in node.items()}
    out = {key: strict(value, names=key in ("properties", "schemas"))
           for key, value in node.items() if key not in DROPPED and not key.startswith("x-kubernetes-")}
    if node.get("x-kubernetes-int-or-string") or node.get("format") == "int-or-string":
        return {"type": ["integer", "string"]}
    if "properties" in out and "additionalProperties" not in out and not node.get("x-kubernetes-preserve-unknown-fields"):
        out["additionalProperties"] = False
    return out


def reachable(schemas: dict, root: str) -> dict:
    """The definitions a root schema refers to, directly or not."""
    keep: dict = {}
    queue = [root]
    while queue:
        name = queue.pop()
        if name not in keep:
            keep[name] = schemas[name]
            text = json.dumps(schemas[name])
            queue += [other for other in schemas if f'"#/components/schemas/{other}"' in text]
    return keep


def kubernetes(url: str, kinds: list[str]) -> list[tuple[str, str, dict]]:
    schemas = json.loads(fetch_text(url))["components"]["schemas"]
    out = []
    for name, schema in schemas.items():
        for gvk in schema.get("x-kubernetes-group-version-kind", []):
            if gvk["kind"] in kinds and gvk["version"] == "v1" and name.endswith("." + gvk["kind"]):
                api = f"{gvk['group']}/v1".lstrip("/")
                body = {"$ref": f"#/components/schemas/{name}", "components": {"schemas": strict(reachable(schemas, name), names=True)}}
                out.append((api, gvk["kind"], body))
    missing = set(kinds) - {kind for _, kind, _ in out}
    if missing:
        raise SystemExit(f"{url}: no schema for {sorted(missing)}")
    return out


def custom(url: str) -> list[tuple[str, str, dict]]:
    spec = yaml.safe_load(fetch_text(url))["spec"]
    out = []
    for version in spec["versions"]:
        body = strict(version["schema"]["openAPIV3Schema"])
        body["properties"]["metadata"] = {"type": "object"}      # type: ignore[index]
        out.append((f"{spec['group']}/{version['name']}", spec["names"]["kind"], body))
    return out


def main() -> int:
    index: dict[str, dict] = {key: entry for key, entry in json.loads((OUT / "index.json").read_text(encoding="utf-8")).items()
                              if entry.get("by_hand")}
    today = datetime.date.today().isoformat()
    jobs = [(K8S + name, kubernetes(K8S + name, kinds)) for name, kinds in KINDS.items()]
    jobs += [(url, custom(url)) for url in CRDS]
    for url, entries in jobs:
        for api, kind, body in entries:
            file = f"{kind.lower()}-{api.replace('/', '-')}.json"
            (OUT / file).write_text(json.dumps(body, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
            index[f"{api}/{kind}"] = {"file": file, "source": url, "licence": "Apache-2.0", "read_at": today}
    (OUT / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"schemas: {len(index)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
