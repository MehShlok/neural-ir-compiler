"""Evaluation-only diagnostic: does each frozen space retain its own endpoint edit?"""
import json
import random

from neural_ir.endpoint_experiment import Encoder, ROOT, corpus, probes, tokens


def main():
    cases = list(probes())
    results = []
    for side, docs in enumerate(corpus()):
        reserved = {tuple(tokens(s)) for case in cases for s in case[side]}
        pool = [d for d in docs if tuple(tokens(d)) not in reserved]
        encoder = Encoder(random.Random(101 + side).sample(pool, min(1200, len(pool))))
        examples = [encoder(case[side]) for case in cases]
        # First name family supplies eight labeled edit directions only for this diagnostic.
        axis = sum(v[1] - v[0] for v in examples[:8])
        margins = [float((v[1] - v[0]) @ axis) for v in examples[8:]]
        results.append(dict(language=["Python","Java"][side], training_cases=8,
                            correct=sum(m > 1e-7 for m in margins), evaluation_cases=16,
                            margins=margins))
    (ROOT/"outputs/endpoint-diagnostic.json").write_text(json.dumps(results, indent=2))
    print([(x["language"],x["correct"]) for x in results])

if __name__ == "__main__":
    main()
