"""Source-grounded, structured adapter for ascending unit-step affine endpoints."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
from .body_alignment import fresh
from .endpoint_experiment import probes,tokens,ROOT
from .endpoint_spellings import alternatives
from .index_evidence import NAME,SHIFT,shift

PY=re.compile(rf"for\s+({NAME})\s+in\s+range\(\s*(-?\d+)\s*,\s*({NAME}){SHIFT}\s*\)\s*:")
JA=re.compile(rf"for\s*\(\s*int\s+({NAME})\s*=\s*(-?\d+)\s*;\s*\1\s*(<=|<)\s*({NAME}){SHIFT}\s*;\s*\1\+\+\s*\)\s*\{{")
OUT=ROOT/"outputs"

@dataclass(frozen=True)
class Endpoint:
    start:int
    stop_offset:int

    def run(self,bound):
        return range(self.start,bound+self.stop_offset)

def adapt(header,origins):
    match=PY.fullmatch(header.strip())
    if match:
        var,start,bound,sign,num=match.groups()
        form="range"
    else:
        match=JA.fullmatch(header.strip())
        if not match:
            raise ValueError("Unsupported counted-loop header")
        var,start,form,bound,sign,num=match.groups()
    if var==bound or form not in origins:
        raise ValueError("Ambiguous bound or missing source evidence")
    return Endpoint(int(start),shift(sign,num)-origins[form])

def evidence():
    base=json.loads((OUT/"endpoint-index-evidence.json").read_text())["evidence"]
    return [(op,row) for op,records in base.items() for row in records]+[
        (row["op"],row) for row in json.loads((OUT/"endpoint-allocation-evidence.json").read_text())]

def fit(records):
    origins={}
    for op,row in records:
        origins[op]=max(origins.get(op,row["delta"]),row["delta"])
    return origins

def evaluate(suite,origins):
    counts=[0,0,0]
    robust=0
    for p in suite:
        query=[adapt(s,origins) for s in p[0]]
        correct=[]
        for i,arm in enumerate(alternatives(p)):
            targets=[adapt(s,origins) for s in arm]
            ok=all(query[k]==targets[k] and query[k]!=targets[1-k] for k in (0,1))
            counts[i]+=ok
            correct.append(ok)
        robust+=all(correct)
    return dict(by_spelling=counts,all_three=robust)

def main():
    suites={"original":list(probes()),"fresh":list(fresh())}
    held={tuple(tokens(s)) for suite in suites.values() for p in suite for arms in ([p[0]],alternatives(p)) for arm in arms for s in arm}
    records=[(op,r) for op,r in evidence() if tuple(tokens(r["header"])) not in held]
    origins=fit(records)
    files=sorted({r["file"] for op,r in records if op=="<="})
    for file in files:
        assert fit([(op,r) for op,r in records if op=="range" or r["file"]!=file])==origins
    results={name:evaluate(suite,origins) for name,suite in suites.items()}
    neg=dict(origins)
    neg["<"],neg["<="]=neg["<="],neg["<"]
    counts={op:sum(k==op for k,r in records) for op in origins}
    report=dict(origins=origins,counts=counts,inclusive_files=files,results=results,
                swapped_control={name:evaluate(suite,neg) for name,suite in suites.items()})
    (OUT/"endpoint-grounded-result.json").write_text(json.dumps(report,indent=2))
    print(report)
if __name__=="__main__":
    main()
