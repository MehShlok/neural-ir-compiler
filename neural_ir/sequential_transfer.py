"""Measure Java sample efficiency and Python retention with the released endpoint model."""
import argparse
from collections import Counter
from itertools import product
import json
from math import floor
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import torch

from .geometric_model import COUNTS, FORMS, ROOT, features, initialize, train_stage

PROBES = list(product((-6, 1, 7), (-5, 0, 3, 8), (-4, 0, 10, 17)))
SEEDS = (7, 17, 29)
BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1762)


def native_traces(java):
    source = {form: [] for form in FORMS}
    for start, shift, n in PROBES:
        source["range"].append(f"n={n}\nfor k in range({start}, n+({shift})):\n    print(k)\nprint('|')")
        for op in FORMS[1:]:
            source[op].append(f'{{int n={n}; for(int k={start}; k {op} n+({shift}); k++) '
                              'System.out.println(k); System.out.println("|");}')
    py = subprocess.check_output([sys.executable, "-"], input="\n".join(source["range"]), text=True)
    scratch = ROOT / "work"
    scratch.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=scratch, suffix=".java", delete_on_close=False) as f:
        f.close()
        path = Path(f.name)
        path.write_text("class Reference { public static void main(String[] args){\n"
                        + "\n".join(source["<"] + source["<="]) + "\n}}")
        ja = subprocess.check_output([java, str(path)], text=True)
    traces = [[int(v) for v in part.split()] for part in (py + ja).split("|")[:-1]]
    assert len(traces) == len(PROBES) * len(FORMS)
    return {form: traces[i*len(PROBES):(i+1)*len(PROBES)] for i, form in enumerate(FORMS)}


def score(coords, truth):
    hits = {}
    for form in FORMS:
        if form not in coords:
            hits[form] = 0  # Missing statistical estimate abstains on this spelling.
            continue
        a, b = coords[form]
        hits[form] = sum(list(range(floor(start+a+0.5), n+floor(shift+b+0.5))) == target
                         for (start, shift, n), target in zip(PROBES, truth[form]))
    return hits


def readout(model):
    encoder, basis = model
    with torch.no_grad():
        values = torch.tensor([features(form) for form in FORMS])
        points = encoder(values) @ torch.linalg.qr(basis).Q
    return dict(zip(FORMS, points.tolist()))


def stream(rows, seed, order):
    samples = [(op, file, d) for op, file, d, count in rows if op != "range" for _ in range(count)]
    random.Random(seed).shuffle(samples)
    if order == "early-inclusive":
        for pos, op in enumerate(FORMS[1:]):
            idx = next(i for i in range(pos, len(samples)) if samples[i][0] == op)
            samples.insert(pos, samples.pop(idx))
    return samples


def run(rows, truth, seed, order):
    py = [row for row in rows if row[0] == "range"]
    models = {name: initialize(seed) for name in ("transfer", "scratch")}
    train_stage(py, *models["transfer"])
    samples = stream(rows, seed, order)
    records = []
    for budget in BUDGETS:
        prefix = [(*k, count) for k, count in Counter(samples[:budget]).items()]
        scores = {}
        for name, model in models.items():
            if budget:
                train_stage(prefix, *model, steps=48, adapt_basis=False)
            scores[name] = score(readout(model), truth)
        table = {}
        for form, _, delta, _ in py + prefix:
            table[form] = (0, min(-delta, table.get(form, (0, float("inf")))[1]))
        scores["statistical"] = score(table, truth)
        records.append(dict(java_examples=budget, inclusive=sum(n for op, _, _, n in prefix if op=="<="),
                            exact=scores))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    torch.set_num_threads(1)
    truth = native_traces(args.java)
    rows = json.loads(COUNTS.read_text())
    assert sum(r[3] for r in rows if r[0] != "range") == BUDGETS[-1]
    runs = []
    for order in ("shuffled", "early-inclusive"):
        for seed in SEEDS:
            checkpoints = run(rows, truth, seed, order)
            summary = {}
            for arm in checkpoints[0]["exact"]:
                hits = [r["exact"][arm] for r in checkpoints]
                exact = [h["<"] + h["<="] == 2*len(PROBES) for h in hits]
                sustained = next((r["java_examples"] for i,r in enumerate(checkpoints) if all(exact[i:])), None)
                summary[arm] = dict(sustained_java=sustained, min_python=min(h["range"] for h in hits),
                                    final_python=hits[-1]["range"])
            runs.append(dict(order=order, seed=seed, checkpoints=checkpoints, summary=summary))
            print(order, seed, summary, flush=True)
    report = dict(probes_per_form=len(PROBES), python_examples=19, java_steps_per_checkpoint=48, runs=runs)
    (ROOT / "outputs/sequential-transfer.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
