"""Controlled endpoint follow-up; run from the project root."""
import argparse
from collections import deque
from pathlib import Path
import hashlib
import json
import random
import re
import sysconfig
import zipfile
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .endpoint_experiment import (ROOT, Encoder, Vec2Vec, WassersteinProcrustes,
                                  MPOptQAPSolver, exact_assignment, probes, tokens)

OUT = ROOT / "outputs"
CHECKS = {600, 2000, 3000, 4000}


def documents(side):
    if side == 0:
        lib = Path(sysconfig.get_path("stdlib"))
        for p in sorted(lib.rglob("*.py")):
            if not {"site-packages", "test", "tests"}.intersection(p.relative_to(lib).parts):
                yield p.read_text(encoding="utf8", errors="replace")
    else:
        with zipfile.ZipFile("C:/Program Files/Java/jdk-24/lib/src.zip") as z:
            for name in sorted(z.namelist()):
                if name.endswith(".java"):
                    yield z.read(name).decode("utf8", "replace")


def inputs(side, rich, rotate_context=False):
    pairs = list(probes())
    reserved = {tuple(tokens(s)) for pair in pairs for s in pair[side]}
    bank = {}
    pattern = re.compile(r"^\s*for\s+\w+\s+in\s+" if side == 0 else r"^\s*for\s*\(")
    for doc in documents(side):
        lines = doc.splitlines()
        for i, line in enumerate(lines):
            if pattern.match(line) and line.strip().endswith((":", "{")[side]):
                bank.setdefault(line.strip(), " ".join(s.strip() for s in lines[i+1:i+4]))
    pool = sorted(h for h in bank if tuple(tokens(h)) not in reserved)
    headers = random.Random(101+side).sample(pool, 1200)
    digest = hashlib.sha256("\n".join(headers).encode()).hexdigest()
    expected = json.loads((OUT/"endpoint-results.json").read_text())["corpus"][side]["sha256"]
    assert digest == expected
    suffixes = [bank[h] for h in headers]
    if rotate_context:
        suffixes = suffixes[601:] + suffixes[:601]
    docs = [h+" "+suffix if rich else h for h, suffix in zip(headers, suffixes)]
    encoder = Encoder(docs)
    snippets = []
    for pair in pairs:
        for h in pair[side]:
            var = h.split()[1] if side == 0 else h.split("int ")[1].split()[0]
            body = f"print({var})" if side == 0 else f"System.out.println({var}); }}"
            snippets.append(h+" "+body if rich else h)
    return encoder(docs), encoder(snippets)


def run(rich, seed):
    x,q = inputs(0,rich)
    y,k = inputs(1,rich)
    rows = []
    path = OUT/f"endpoint-followup-{'context' if rich else 'header'}-{seed}.json"
    def record(model, name, step, losses=None):
        scores = model.similarity(q,k).detach()
        margins = []
        for i in range(0,48,2):
            margins.append([float(scores[i,i]-scores[i,i+1]), float(scores[i+1,i+1]-scores[i+1,i])])
        margins = np.array(margins)
        assert np.isfinite(margins).all()
        row = dict(method=name, step=step, both=int((margins>1e-7).all(1).sum()),
                   correct=int((margins>1e-7).sum()), margins=margins.tolist(), mean_last_100_loss=losses)
        rows.append(row)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, indent=2))
        temp.replace(path)
        print(path.stem,name,step,row["both"],row["correct"],losses,flush=True)
    with patch.object(MPOptQAPSolver,"solve",exact_assignment):
        geo = WassersteinProcrustes(num_clusters=6,num_restarts=6,batch_size=128,num_iterations=30)
        record(geo.fit(x,y,randomness=seed),"GeoWarP",30)
    model = Vec2Vec(batch_size=64,num_steps=max(CHECKS),hidden_dim=64,device="cpu")
    step = 0
    recent = deque(maxlen=100)
    original = model.training_step
    def observe(a,b):
        nonlocal step
        out = original(a,b)
        step += 1
        recent.append(float(out["translator"]))
        if step in CHECKS:
            model.translator.eval()
            record(model,"vec2vec",step,float(np.mean(recent)))
            model.translator.train()
        return out
    model.training_step = observe
    model.fit(x,y,randomness=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--context",action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        torch.set_num_threads(1)
        run(args.context,args.seed)

