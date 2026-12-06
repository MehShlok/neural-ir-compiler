"""Retest learned inclusive-endpoint retention during Java-to-Python adaptation."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import random
import torch

from .geometric_model import COUNTS, ROOT, initialize, train_stage
from .sequential_transfer import native_traces, readout, score

SEEDS = (7, 17, 29, 41, 53)
BUDGETS = (1, 2, 4, 8, 16, 19)


def trial(rows, truth, seed, initial_forms):
    java = [r for r in rows if r[0] in initial_forms]
    python = [(op, file, delta) for op, file, delta, n in rows if op == "range" for _ in range(n)]
    random.Random(seed).shuffle(python)
    pretrained = initialize(seed)
    initial = score(readout(pretrained), truth)
    train_stage(java, *pretrained)
    learned = score(readout(pretrained), truth)
    # Keep one tightest observed index constraint for each prior spelling.
    anchors = [(*max((r for r in java if r[0] == form), key=lambda r: r[2])[:3], 1)
               for form in initial_forms]
    models = {"no_replay": pretrained, "anchor_replay": deepcopy(pretrained), "scratch": initialize(seed)}
    history = []
    for budget in BUDGETS:
        batch = [(*key, n) for key, n in Counter(python[:budget]).items()]
        results = {}
        for name, model in models.items():
            evidence = batch + anchors if name == "anchor_replay" else batch
            train_stage(evidence, *model, steps=48, adapt_basis=False)
            results[name] = score(readout(model), truth)
        estimates = {}
        for op, _, delta, _ in java + batch:
            estimates[op] = (0, min(-delta, estimates.get(op, (0, float("inf")))[1]))
        results["statistical"] = score(estimates, truth)
        history.append(dict(python_examples=budget, exact=results))
    return dict(seed=seed, pretraining_forms=initial_forms, initial=initial, trained=learned, checkpoints=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = json.loads(COUNTS.read_text())
    truth = native_traces(args.java)
    runs = [trial(rows, truth, seed, forms) for forms in (["<", "<="], ["<="]) for seed in SEEDS]
    (ROOT / "outputs/reverse-retention.json").write_text(json.dumps(runs, indent=2) + "\n")
    for run in runs:
        print(run["pretraining_forms"],run["seed"],run["initial"]["<="],run["trained"]["<="],
              {arm: (min(c["exact"][arm]["<="] for c in run["checkpoints"]), h["<="], h["range"])
               for arm,h in run["checkpoints"][-1]["exact"].items()})

if __name__ == "__main__":
    main()
