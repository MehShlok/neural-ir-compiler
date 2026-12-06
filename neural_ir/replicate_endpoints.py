"""Replicate the endpoint experiment and audit every saved margin."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .endpoint_followup import OUT, run
from . import endpoint_orientation, endpoint_calibration
from .log_endpoint_checkpoints import record

def audit(path):
    rows = json.loads(path.read_text())
    assert [(r["method"],r["step"]) for r in rows] == [
        ("GeoWarP",30), *(("vec2vec",k) for k in (600,2000,3000,4000))]
    for row in rows:
        m = np.array(row["margins"])
        assert m.shape == (24,2) and np.isfinite(m).all()
        assert int((m>1e-7).all(1).sum()) == row["both"]
        assert int((m>1e-7).sum()) == row["correct"]
    return rows

def main():
    with threadpool_limits(1):
        torch.set_num_threads(1)
        for seed in (13,23):
            for context in (False,True):
                kind = "context" if context else "header"
                path = OUT/f"endpoint-followup-{kind}-{seed}.json"
                if path.exists():
                    audit(path)
                else:
                    run(context,seed)
                    audit(path)
                record()
    paths = sorted(OUT.glob("endpoint-followup-*.json"))
    assert len(paths)==6
    results = {p.stem:audit(p) for p in paths}
    endpoint_orientation.main()
    endpoint_calibration.main()
    report = ["# Endpoint reversal results", "", "Both Python queries must retrieve their matching Java endpoint. Each cell counts successes out of 24.", "",
              "| Run | GeoWarP | vec2vec 600 | 2000 | 3000 | 4000 |","|---|---:|---:|---:|---:|---:|"]
    for name, rows in results.items():
        report.append("| "+name.removeprefix("endpoint-followup-")+" | "+" | ".join(str(r["both"]) for r in rows)+" |")
    (OUT/"ENDPOINT_FOLLOWUP.md").write_text("\n".join(report)+"\n")
    record()

if __name__=="__main__":
    main()
