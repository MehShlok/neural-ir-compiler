"""Controlled replay-budget probe. Learn the missing operator from unpaired wrapper definitions."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LANGS = ("Python", "Java", "JavaScript", "SQL")
OPS = ("+", "-", "*", "&", "|", "<<", ">>", "%")
INPUTS = ((1, 1), (6, 2), (11, 3), (19, 4), (28, 5), (45, 2), (79, 3))
WIDTH = 64


def definitions(lang, index, count):
    # Separate synthetic vocabularies; the operator is visible only during fitting.
    names = [f"op_{index}_{j}" for j in range(count)]
    random.Random(81 + index).shuffle(names)
    rows = []
    for name, op in zip(names, OPS):
        expression = f"x {op} y"
        if lang == "Python":
            text = f"def {name}(x, y): return {expression}"
        elif lang == "Java":
            text = f"static int {name}(int x, int y) {{ return {expression}; }}"
        elif lang == "JavaScript":
            text = f"function {name}(x, y) {{ return {expression}; }}"
        else:
            text = f"CREATE VIEW {name} AS SELECT x, y, {expression} AS result FROM inputs;"
        rows.append((name, text))
    return rows


def evidence(rows):
    targets = []
    for _, text in rows:
        match = re.search(r"\bx (<<|>>|[+*%&|\-]) y\b", text)
        targets.append(OPS.index(match[1]))
    return np.array(targets)


def oracle(lang, rows, java):
    # Invoke each definition on inputs never presented during fitting.
    names, defs = zip(*rows)
    calls = [f"{name}({x},{y})" for name in names for x, y in INPUTS]
    if lang == "SQL":
        with sqlite3.connect(":memory:") as db:
            db.execute("create table inputs(x integer, y integer)")
            db.executemany("insert into inputs values(?,?)", INPUTS)
            for text in defs:
                db.execute(text)
            return np.array([[db.execute(f"select result from {name} where x=? and y=?", pair).fetchone()[0]
                              for pair in INPUTS] for name in names])
    if lang == "Java":
        path = ROOT / "work/ContinualNative.java"
        path.parent.mkdir(exist_ok=True)
        path.write_text("class ContinualNative {" + "\n".join(defs) +
                        " public static void main(String[] args){" +
                        "".join(f"System.out.println({call});" for call in calls) + "}}")
        output = subprocess.check_output([java, str(path)], text=True)
    else:
        cmd = [sys.executable, "-"] if lang == "Python" else ["node", "-"]
        printer = "print" if lang == "Python" else "console.log"
        src = "\n".join([*defs, *(f"{printer}({c})" for c in calls)])
        output = subprocess.check_output(cmd, input=src, text=True)
    return np.array(output.split(), dtype=int).reshape(len(names), -1)


def encode(name, projection):
    # Fixed hashed character trigrams and tanh features shared by all head updates.
    v = np.zeros(96)
    padded = "^" + name + "$"
    for i in range(len(padded) - 2):
        gram = padded[i:i+3].encode()
        v[int.from_bytes(hashlib.sha256(gram).digest()[:4], "big") % len(v)] += 1
    return np.tanh(v @ projection)


def run(tasks, references, seed, method, reverse):
    rng = np.random.default_rng(seed)
    projection = rng.normal(0, .5, (96, WIDTH))
    head = np.zeros((WIDTH, len(OPS)))
    basis = np.empty((WIDTH, 0))
    buffer, table, history = [], {}, []
    seen = 0
    accumulated = np.zeros_like(head)
    if method.startswith("ridge"):
        width = int(method[5:])
        projection = projection[:, :width]
        head = head[:width].copy()
        inverse_gram = np.eye(width) / 0.01
    order = list(reversed(tasks)) if reverse else list(tasks)
    for stage, lang in enumerate(order):
        rows = tasks[lang]
        keys = [r[0] for r in rows]
        labels = evidence(rows)
        features = np.stack([encode(k, projection) for k in keys])
        targets = np.eye(len(OPS))[labels]
        if method == "table":
            table.update(zip(keys, labels))
        elif method.startswith("ridge"):
            # Recursive ridge regression. Only the inverse Gram and readout persist.
            for key, target in zip(features, targets):
                preconditioned = inverse_gram @ key
                gain = preconditioned / (1 + key @ preconditioned)
                head += np.outer(gain, target - key @ head)
                inverse_gram -= np.outer(gain, preconditioned)
        elif method == "merge":
            # Each specialist starts from the same zero head; merge task deltas by addition.
            accumulated += np.linalg.pinv(features) @ targets
            head = accumulated
        elif method in ("edit", "project8", "project32"):
            free = features - (features @ basis) @ basis.T
            if method == "edit":
                for key, value in zip(features, targets):
                    head += np.outer(key, value - key @ head) / (key @ key)
            else:
                # Solve the current least-squares gradient update in the protected nullspace.
                head += np.linalg.pinv(free, rcond=1e-9) @ (targets - features @ head)
                room = int(method[7:]) - basis.shape[1]
                u, s, _ = np.linalg.svd(free.T, full_matrices=False)
                retain = min(room, int(np.sum(s > 1e-8)))
                basis = np.column_stack((basis, u[:, :retain]))
        elif method in ("replay4", "replay16", "sequential"):
            examples = list(zip(keys, labels)) + buffer
            x = np.stack([encode(k, projection) for k, _ in examples])
            y = np.eye(len(OPS))[[v for _, v in examples]]
            head += np.linalg.pinv(x) @ (y - x @ head)
            if method.startswith("replay"):
                limit = int(method[6:])
                for pair in zip(keys, labels):
                    seen += 1
                    if len(buffer) < limit:
                        buffer.append(pair)
                    else:
                        j = rng.integers(seen)
                        if j < limit:
                            buffer[j] = pair
        scores = {}
        for old in order[:stage+1]:
            old_keys = [r[0] for r in tasks[old]]
            preds = ([table[k] for k in old_keys] if method == "table" else
                     np.argmax(np.stack([encode(k, projection) for k in old_keys]) @ head, axis=1))
            actual = references[old]
            expected = references["primitives"][preds]
            scores[old] = int((actual == expected).all(axis=1).sum())
        history.append(dict(stage=lang, exact=scores, buffer=len(buffer), rank=basis.shape[1]))
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    tasks = {lang: definitions(lang, i, len(OPS)) for i, lang in enumerate(LANGS)}
    references = {lang: oracle(lang, rows, args.java) for lang, rows in tasks.items()}
    import operator
    primitives = (operator.add, operator.sub, operator.mul, operator.and_, operator.or_,
                  operator.lshift, operator.rshift, operator.mod)
    references["primitives"] = np.array([[op(x, y) for x, y in INPUTS] for op in primitives])
    assert len(np.unique(references["primitives"], axis=0)) == len(OPS)
    methods = ("sequential", "edit", "replay4", "replay16", "merge", "project8", "project32", "table", "ridge16", "ridge32", "ridge64")
    report = []
    for count in (2, 4, 8):
        subset = {lang: rows[:count] for lang, rows in tasks.items()}
        for reverse in (False, True):
            for seed in (7, 17, 29, 41, 53):
                for method in methods:
                    hist = run(subset, {**references, **{lang: references[lang][:count] for lang in tasks}},
                               seed, method, reverse)
                    report.append(dict(operations=count, reverse=reverse, seed=seed, method=method, stages=hist))
    out = ROOT / "outputs/continual-methods.json"
    out.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    for method in methods:
        print(method, [sum(sum(r["stages"][-1]["exact"].values()) for r in report
                           if r["operations"]==count and r["method"]==method) / 10 for count in (2,4,8)])
if __name__ == "__main__":
    main()
