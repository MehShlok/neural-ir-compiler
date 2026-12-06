"""Check the complete factorial experiment directly against per-query observations."""
import json
import math
from pathlib import Path

OUT = Path("outputs")
def main():
    table=[]
    for seed in (3,13,23):
        seed_rows={}
        for kind in ("header","context"):
            runs=json.loads((OUT/f"endpoint-followup-{kind}-{seed}.json").read_text())
            assert [(r["method"],r["step"]) for r in runs]==[("GeoWarP",30),*(("vec2vec",s) for s in (600,2000,3000,4000))]
            for r in runs:
                ms=r["margins"]
                assert len(ms)==24 and all(len(v)==2 and all(math.isfinite(x) for x in v) for v in ms)
                assert sum(min(v)>1e-7 for v in ms)==r["both"]
                assert sum(x>1e-7 for v in ms for x in v)==r["correct"]
            seed_rows[kind]=runs
        for step in (600,2000,3000,4000):
            a,b=([min(v)>1e-7 for v in next(r for r in seed_rows[k] if r["step"]==step)["margins"]] for k in ("header","context"))
            table.append(dict(seed=seed,step=step,header=sum(a),context=sum(b),gained=sum(y and not x for x,y in zip(a,b)),lost=sum(x and not y for x,y in zip(a,b))))
    (OUT/"endpoint-paired-audit.json").write_text(json.dumps(table,indent=2))
    print([r for r in table if r["step"]==4000])

if __name__=="__main__":
    main()
