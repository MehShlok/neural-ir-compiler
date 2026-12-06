"""Fit a shared endpoint plane from unpaired source-index observations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "outputs/geometric-source-counts.json"
FORMS = ["range", "<", "<="]
ALPHABET = "range<="
WIDTH = 5


def rebuild_counts():
    directory = COUNTS.parent
    direct = json.loads((directory / "endpoint-index-evidence.json").read_text())["evidence"]
    rows = [(op, row) for op, group in direct.items() for row in group]
    allocated = json.loads((directory / "endpoint-allocation-evidence.json").read_text())
    rows.extend((row["op"], row) for row in allocated)
    counts = Counter((op, row["file"], row["delta"]) for op, row in rows)
    COUNTS.write_text(json.dumps([list(key) + [n] for key, n in sorted(counts.items())],
                                 separators=(",", ":")) + "\n")


def features(form):
    return [float(pos < len(form) and form[pos] == ch)
            for pos in range(WIDTH) for ch in ALPHABET]


def initialize(seed):
    torch.manual_seed(seed)
    x = torch.tensor([features(form) for form in FORMS])
    encoder = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 4))
    basis = nn.Parameter(torch.randn(4, 2))
    return encoder, basis


def train_stage(rows, encoder, basis, steps=600, adapt_basis=True):
    active = [form for form in FORMS if any(row[0] == form for row in rows)]
    x = torch.tensor([features(form) for form in active])
    parameters = list(encoder.parameters())
    if adapt_basis:
        parameters.append(basis)
    optimizer = torch.optim.Adam(parameters, lr=0.016)
    counts = Counter()
    for form, _, delta, count in rows:
        counts[active.index(form), -delta] += count
    totals = [sum(n for (i, _), n in counts.items() if i == j) for j in range(3)]
    idx = [i for i, _ in counts]
    observations = torch.tensor([k for _, k in counts])
    weights = torch.tensor([n / totals[i] for (i, _), n in counts.items()])
    # The lower tail estimates the tightest directly observed array boundary.
    # Equal weight per spelling avoids drowning the six inclusive observations.
    for epoch in range(steps):
        if epoch == steps * 3 // 4:
            optimizer.param_groups[0]["lr"] = 0.002
        directions = torch.linalg.qr(basis if adapt_basis else basis.detach()).Q
        vectors = encoder(x)
        coordinates = vectors @ directions
        residual = observations - coordinates[idx, 1]
        quantile = torch.maximum(0.10 * residual, -0.90 * residual)
        loss = ((quantile * weights).sum() + coordinates[:, 0].square().mean()
                + (vectors - coordinates @ directions.T).square().mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def fit(rows, seed):
    encoder, basis = initialize(seed)
    train_stage(rows, encoder, basis)
    x = torch.tensor([features(form) for form in FORMS])
    with torch.no_grad():
        directions = torch.linalg.qr(basis).Q
        coords = encoder(x) @ directions
    return dict(alphabet=ALPHABET, width=WIDTH, directions=directions.tolist(),
                layers=[dict(weight=l.weight.detach().tolist(), bias=l.bias.detach().tolist())
                        for l in (encoder[0], encoder[2])]), coords.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-counts", action="store_true")
    args = parser.parse_args()
    if args.rebuild_counts:
        rebuild_counts()
    torch.set_num_threads(1)
    rows = json.loads(COUNTS.read_text())
    model, coords = fit(rows, 7)
    cases = {}
    for file in sorted({row[1] for row in rows if row[0] == "<="}):
        subset = [row for row in rows if row[0] == "range" or row[1] != file]
        _, cases[str(file)] = fit(subset, 7)
    controls = {}
    for seed in (17, 29):
        _, controls[str(seed)] = fit(rows, seed)
    # Evaluation only: no execution targets or expected coordinate labels in fit().
    expected = [[0, 0], [0, 0], [0, 1]]
    for result in [coords, *cases.values(), *controls.values()]:
        assert [[round(v) for v in point] for point in result] == expected, result
    (ROOT / "docs/weights.js").write_text("const neuralWeights = " + json.dumps(model) +
        ";\nif (typeof module !== 'undefined') module.exports = neuralWeights;\n")
    report = dict(forms=FORMS, coordinates=coords, leave_one_inclusive_file_out=cases,
                  other_seeds=controls)
    (ROOT / "outputs/geometric-fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(coords))

if __name__ == "__main__":
    main()
