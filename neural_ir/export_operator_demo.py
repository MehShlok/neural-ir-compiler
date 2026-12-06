"""Export public fixtures and recorded comparison scores for the browser demo."""
import argparse
import json

import numpy as np

from .continual_methods import ROOT, LANGS, OPS, INPUTS, WIDTH, definitions, encode, oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    projection = np.random.default_rng(7).normal(0, .5, (96, WIDTH))[:, :32]
    groups = {}
    for index, lang in enumerate(LANGS):
        rows = definitions(lang, index, len(OPS))
        traces = oracle(lang, rows, args.java)
        groups[lang] = [dict(name=name, source=text, features=encode(name, projection).tolist(),
                             outputs=trace.tolist()) for (name, text), trace in zip(rows, traces)]
    runs = json.loads((ROOT/"outputs/continual-methods.json").read_text())
    comparison = {}
    for row in runs:
        if row["operations"] == 8:
            total = sum(row["stages"][-1]["exact"].values())
            comparison.setdefault(row["method"], []).append(total)
    fixture = dict(ops=OPS, inputs=INPUTS, groups=groups,
                   means={k: sum(v)/len(v) for k,v in comparison.items()})
    (ROOT/"docs/operator-data.js").write_text("const operatorData = " + json.dumps(fixture) + ";\n")

if __name__ == "__main__":
    main()
