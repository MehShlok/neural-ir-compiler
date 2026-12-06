"""Induce the backwards dependency step from forward substitution in straight-line source."""
from itertools import product
import ast


def features(name, target, operands, needed):
    return name == target, name in operands, name in needed, target in needed


def fit_transfer():
    # Static self-generated targets: replace a use of an assigned variable by its
    # defining expression. No loop graphs, values, traces or native calls in fit.
    names = ("x", "y", "z")
    observations = {}
    expressions = ("0", "x", "y", "z", *(f"{a}+{b}" for a,b in product(names, repeat=2)))
    for target, rhs, result in product(names, expressions, expressions):
        stmt, output = ast.parse(f"{target} = {rhs}\n{result}").body
        operands = {n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)}
        needed = {n.id for n in ast.walk(output.value) if isinstance(n, ast.Name)}
        # Forward substitution supplies the input dependencies of this output.
        before = set()
        for leaf in ast.walk(output.value):
            if isinstance(leaf, ast.Name):
                definition = stmt.value if leaf.id == target else leaf
                before.update(n.id for n in ast.walk(definition) if isinstance(n, ast.Name))
        for name in names:
            key = features(name, target, operands, needed)
            if key in observations and observations[key] != (name in before):
                raise ValueError("Inconsistent dependency observations")
            observations[key] = name in before
    return observations


def transfer(rule, target, operands, needed):
    return {name for name in needed | operands | {target}
            if rule[features(name,target,operands,needed)]}
