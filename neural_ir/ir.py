from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from torch import Tensor


@dataclass(frozen=True)
class NIRNode:
    """One explicit operation in the shared Neural IR control-flow graph."""

    id: str
    op: str
    args: Mapping[str, int | str]
    edges: Mapping[str, str]


@dataclass(frozen=True)
class NIRProgram:
    nodes: tuple[NIRNode, ...]
    entry: str
    node_vectors: Mapping[str, Tensor] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("NIR node IDs must be unique")
        known = set(ids)
        if self.entry not in known:
            raise ValueError(f"Unknown NIR entry node: {self.entry}")
        for node in self.nodes:
            for destination in node.edges.values():
                if destination not in known:
                    raise ValueError(f"{node.id} points to missing node {destination}")
        if self.node_vectors:
            if set(self.node_vectors) != known:
                raise ValueError("When present, every NIR node must have exactly one vector")
            dimensions = {
                vector.shape[-1]
                for vector in self.node_vectors.values()
                if getattr(vector, "ndim", 0) == 1
            }
            if len(dimensions) != 1 or any(vector.ndim != 1 for vector in self.node_vectors.values()):
                raise ValueError("NIR node vectors must be one-dimensional and share a dimension")

    @property
    def by_id(self) -> dict[str, NIRNode]:
        return {node.id: node for node in self.nodes}


@dataclass(frozen=True)
class ExecutionResult:
    stdout: str
    steps: int
    final_state: Mapping[str, int]


def counted_print_loop(start: int, stop_exclusive: int, variable: str) -> NIRProgram:
    """Build the normalized graph used by the initial Python/Java subset."""
    return NIRProgram(
        entry="initialize",
        nodes=(
            NIRNode(
                "initialize",
                "set_const",
                {"variable": variable, "value": start},
                {"next": "condition"},
            ),
            NIRNode(
                "condition",
                "test_lt_const",
                {"variable": variable, "limit": stop_exclusive},
                {"true": "emit", "false": "halt"},
            ),
            NIRNode("emit", "print_int", {"variable": variable}, {"next": "increment"}),
            NIRNode(
                "increment",
                "add_const",
                {"variable": variable, "amount": 1},
                {"next": "condition"},
            ),
            NIRNode("halt", "halt", {}, {}),
        ),
    )


class NIRInterpreter:
    """Small deterministic runtime for the supported NIR operations."""

    def execute(self, program: NIRProgram, max_steps: int = 100_000) -> ExecutionResult:
        nodes = program.by_id
        state: dict[str, int] = {}
        output: list[str] = []
        pc = program.entry

        for step_number in range(1, max_steps + 1):
            node = nodes[pc]
            if node.op == "set_const":
                state[str(node.args["variable"])] = int(node.args["value"])
                pc = node.edges["next"]
            elif node.op == "test_lt_const":
                variable = str(node.args["variable"])
                pc = (
                    node.edges["true"]
                    if state[variable] < int(node.args["limit"])
                    else node.edges["false"]
                )
            elif node.op == "print_int":
                output.append(str(state[str(node.args["variable"])]))
                pc = node.edges["next"]
            elif node.op == "add_const":
                variable = str(node.args["variable"])
                state[variable] += int(node.args["amount"])
                pc = node.edges["next"]
            elif node.op == "halt":
                stdout = "\n".join(output)
                if output:
                    stdout += "\n"
                return ExecutionResult(stdout, step_number, dict(state))
            else:
                raise ValueError(f"Unsupported NIR operation: {node.op}")

        raise RuntimeError(f"NIR exceeded the {max_steps} step limit")
