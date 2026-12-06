"""Test source-free readout projection on the original reverse-retention benchmark."""
import argparse
from copy import deepcopy
import json
import random

import torch
from .geometric_model import COUNTS, ROOT, features, initialize, train_stage
from .sequential_transfer import native_traces, readout, score


def adapt(model, rows, protected):
    encoder, basis = model
    directions = torch.linalg.qr(basis.detach()).Q
    params = list(encoder[-1].parameters())
    optimizer = torch.optim.Adam(params, lr=.016)
    x = torch.tensor([features("range")])
    hidden = encoder[:2](x).detach()
    observations = torch.tensor([-row[2] for row in rows], dtype=torch.float32)
    for step in range(48):
        if step == 36:
            optimizer.param_groups[0]["lr"] = .002
        before = torch.cat((params[0], params[1][:, None]), dim=1).detach().clone()
        z = encoder[-1](hidden)
        coords = z @ directions
        residual = observations - coords[0, 1]
        loss = (torch.maximum(.1*residual, -.9*residual).mean() + coords[0,0].square()
                + (z - coords @ directions.T).square().mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if protected is not None:
            with torch.no_grad():
                delta = torch.cat((params[0], params[1][:, None]), dim=1) - before
                updated = before + delta - (delta @ protected) @ protected.T
                params[0].copy_(updated[:, :-1])
                params[1].copy_(updated[:, -1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    torch.set_num_threads(1)
    truth = native_traces(args.java)
    rows = json.loads(COUNTS.read_text())
    java = [r for r in rows if r[0] != "range"]
    results = []
    for seed in (7,17,29,41,53):
        model = initialize(seed)
        train_stage(java, *model)
        base = score(readout(model), truth)
        with torch.no_grad():
            h = model[0][:2](torch.tensor([features("<"), features("<=")]))
            protected = torch.linalg.qr(torch.cat((h,torch.ones(2,1)),dim=1).T).Q.contiguous()
        python = [r for r in rows if r[0]=="range" for _ in range(r[3])]
        random.Random(seed).shuffle(python)
        for arm in ("readout_only", "projected_readout"):
            current = deepcopy(model)
            stages = []
            for budget in (1,2,4,8,16,19):
                adapt(current,python[:budget],protected if arm=="projected_readout" else None)
                stages.append(score(readout(current),truth))
            print(seed,arm,base,stages[-1],flush=True)
            results.append(dict(seed=seed,method=arm,before=base,after=stages))
    (ROOT/"outputs/projected-endpoints.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__ == "__main__":
    main()
