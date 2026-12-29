"""The snapshot keeps every spelling of a llama-server option, the long form included."""
from __future__ import annotations

from snapshot_flags import cpp_flags, table_flags

README = """| `-cb, --cont-batching, -nocb, --no-cont-batching` | enable `--nothing` (default: on) |
| `-np, --parallel N` | number of slots |
"""
SOURCE = """
    add_opt(common_arg(
        {"-cb", "--cont-batching"},
        {"-nocb", "--no-cont-batching"},
        "use with --nothing"
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg({"--shared"}, "N", "text", [](common_params & p, int v) {}));
    add_opt(common_arg({"--other-program"}, "text").set_examples({LLAMA_EXAMPLE_IMATRIX}));
"""


def test_every_spelling_in_the_readme_table():
    assert table_flags(README) == {"-cb", "--cont-batching", "-nocb", "--no-cont-batching", "-np", "--parallel"}


def test_source_declarations_of_the_server_only():
    assert cpp_flags(SOURCE) == {"-cb", "--cont-batching", "-nocb", "--no-cont-batching", "--shared"}
