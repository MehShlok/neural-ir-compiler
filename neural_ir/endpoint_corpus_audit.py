"""Count visible endpoint spellings in the exact sampled training headers."""
import ast
import hashlib
import json
import random
import re
from collections import Counter
from .endpoint_experiment import ROOT, corpus, probes, tokens


def classify_python(line):
    try:
        it = ast.parse(line + "\n    pass").body[0].iter
    except (SyntaxError, AttributeError):
        return "other"
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and it.args):
        return "other"
    bound = it.args[min(1, len(it.args)-1)]
    if isinstance(bound, ast.BinOp) and isinstance(bound.op, ast.Add) and isinstance(bound.right, ast.Constant) and bound.right.value == 1:
        return "range_stop_plus_one"
    return "range_other_stop"


def classify_java(line):
    clauses = line.split(";")
    if len(clauses) == 3:
        condition = tokens(clauses[1])
        if "<=" in condition:
            return "condition_has_le"
        if "<" in condition:
            return "condition_has_lt"
    return "other"


def main():
    manifest = json.loads((ROOT/"outputs/endpoint-results.json").read_text())["corpus"]
    result = {}
    for side, docs in enumerate(corpus()):
        reserved = {tuple(tokens(s)) for pair in probes() for s in pair[side]}
        pool = [d for d in docs if tuple(tokens(d)) not in reserved]
        sample = random.Random(101+side).sample(pool,1200)
        assert hashlib.sha256("\n".join(sample).encode()).hexdigest()==manifest[side]["sha256"]
        classify = (classify_python,classify_java)[side]
        result[("Python","Java")[side]] = dict(Counter(map(classify,sample)))
    print(result)
    (ROOT/"outputs/endpoint-corpus-audit.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
