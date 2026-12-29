"""Choosing a server: hard requirements first, then weighted criteria."""

# Properties confirmed by the documentation of the pinned versions.
FEATURES: dict[str, set[str]] = {
    "vLLM": {"FP8 weights", "key check", "JSON schema"},
    "SGLang": {"FP8 weights", "GGUF weights", "key check", "JSON schema"},
    "TensorRT LLM": {"FP8 weights", "JSON schema"},
    "llama.cpp": {"GGUF weights", "key check", "JSON schema", "no Python needed"},
}
# Scores from 0 to 3 are assumed: the team that will run the server assigns them.
SCORES: dict[str, dict[str, int]] = {
    "vLLM": {"experience": 3, "diagnostics": 3, "updates": 2, "simplicity": 1},
    "SGLang": {"experience": 1, "diagnostics": 3, "updates": 1, "simplicity": 1},
    "TensorRT LLM": {"experience": 0, "diagnostics": 1, "updates": 3, "simplicity": 0},
    "llama.cpp": {"experience": 2, "diagnostics": 2, "updates": 1, "simplicity": 3},
}
WEIGHTS: dict[str, int] = {"experience": 3, "diagnostics": 3, "updates": 2, "simplicity": 1}
SITES: dict[str, set[str]] = {
    "voice line": {"FP8 weights", "key check", "JSON schema"},
    "gateway checks keys": {"FP8 weights", "JSON schema"},
    "clinic workstation": {"GGUF weights", "JSON schema", "no Python needed"},
}


def total(server: str, weights: dict[str, int]) -> int:
    return sum(weight * SCORES[server][name] for name, weight in weights.items())


def ranking(servers: list[str], weights: dict[str, int]) -> list[str]:
    return sorted(servers, key=lambda server: -total(server, weights))


def choose(required: set[str], weights: dict[str, int]) -> list[str]:
    """The servers that meet every requirement, highest score first."""
    admitted = [server for server in FEATURES if required <= FEATURES[server]]
    return ranking(admitted, weights)


def show(servers: list[str], weights: dict[str, int]) -> str:
    return ", ".join(f"{server} {total(server, weights)}" for server in servers)


if __name__ == "__main__":
    everyone = ranking(list(FEATURES), WEIGHTS)
    print("score alone:", show(everyone, WEIGHTS))
    for site, required in SITES.items():
        print(f"{site}: {show(choose(required, WEIGHTS), WEIGHTS)}")
        for server in everyone:
            if missing := required - FEATURES[server]:
                print(f"  {server} is out, lacks: {', '.join(sorted(missing))}")

    line, station = SITES["voice line"], SITES["clinic workstation"]
    no_experience = WEIGHTS | {"experience": 0}
    print("line without experience:", show(choose(line, no_experience), no_experience))
    assert everyone[:2] == ["vLLM", "llama.cpp"]          # the score alone puts llama.cpp second
    assert choose(line, WEIGHTS) == ["vLLM", "SGLang"]
    assert choose(station, WEIGHTS) == ["llama.cpp"]      # the leader by score is unsuitable here
    assert len(choose(SITES["gateway checks keys"], WEIGHTS)) == 3
