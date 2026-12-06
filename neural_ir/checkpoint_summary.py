"""Summarize verified checkpoints without modifying the chronological notebook."""
import json
from pathlib import Path
from collections import Counter

out = Path("outputs")
lines = ["# Endpoint experiments", "", "## 2026-12-06", "",
         "A reversal passes when both Python endpoint queries retrieve the correct Java loop. Each cell counts passing reversals out of 24. An empty cell means the checkpoint has not been recorded.", "",
         "| Input | Seed | GeoWarP | vec2vec 600 | 2,000 | 3,000 | 4,000 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
for seed in (3,13,23):
    for kind in ("header","context"):
        path = out / f"endpoint-followup-{kind}-{seed}.json"
        scores={}
        for r in json.loads(path.read_text()) if path.exists() else []:
            m=r["margins"]
            assert len(m)==24 and all(len(pair)==2 for pair in m)
            assert sum(min(pair)>1e-7 for pair in m)==r["both"]
            assert sum(v>1e-7 for pair in m for v in pair)==r["correct"]
            scores[r["step"]]=str(r["both"])
        lines.append("| "+" | ".join([kind,str(seed)]+[scores.get(i,"") for i in (30,600,2000,3000,4000)])+" |")
lines += ["", "Fitting used unpaired source text. The 24 cases reuse the same endpoint template with different counters, bounds and start values. Training duration was fixed in advance. A final checkpoint records the result at the budget limit and does not establish convergence.", "",
          "The [project log](PROJECT_LOG.md) records decisions, controls and interpretation. The [experiment notes](ENDPOINT_EXPERIMENT.md) describe the original pilot."]
(out/"ENDPOINT_CHECKPOINTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
