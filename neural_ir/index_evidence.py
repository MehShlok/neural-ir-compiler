"""Estimate endpoint offsets from observed same-array indexing, without paired programs."""
from collections import Counter
import json
import re
from .endpoint_followup import documents, OUT
from .body_alignment import fresh
from .endpoint_experiment import probes
from .endpoint_spellings import alternatives

NAME=r"[A-Za-z_]\w*"
OBJ=rf"{NAME}(?:\.{NAME})*"
SHIFT=r"(?:\s*([+-])\s*(\d+))?"
PY=re.compile(rf"^(\s*)for\s+({NAME})\s+in\s+range\(\s*(?:(?:0|1)\s*,\s*)?len\(\s*({OBJ})\s*\){SHIFT}\s*\)\s*:")
JA=re.compile(rf"^(\s*)for\s*\(\s*int\s+({NAME})\s*=\s*(?:0|1)\s*;\s*\2\s*(<=|<)\s*({OBJ})\.length{SHIFT}\s*;\s*(?:\2\s*\+\+|\+\+\s*\2)\s*\)\s*\{{")
def shift(sign,num):
    return int(num or 0)*(-1 if sign=="-" else 1)

def collect(side):
    buckets={}
    for file_no,doc in enumerate(documents(side)):
        lines=doc.splitlines()
        for idx,line in enumerate(lines):
            m=(PY if side==0 else JA).match(line)
            if not m: continue
            if side==0:
                indent,var,array,sign,num=m.groups()
                op="range"
            else:
                indent,var,op,array,sign,num=m.groups()
            access=re.compile(rf"(?<![.\w]){re.escape(array)}\s*\[\s*{var}{SHIFT}\s*\]")
            seen=set()
            for body in lines[idx+1:idx+9]:
                if not body.strip(): continue
                if len(body)-len(body.lstrip())<=len(indent): break
                # Use direct, unconditional statements only. Avoid deriving bounds from guarded accesses.
                if body.lstrip().startswith(("if ","if(","for ","for(","while ","while(","try","switch","//","#","/*","*")): break
                for match in access.finditer(body):
                    key=(line.strip(),body.strip())
                    if key in seen: continue
                    seen.add(key)
                    buckets.setdefault(op,{})[key]=dict(file=file_no,line=idx+1,delta=shift(sign,num)+shift(*match.groups()),header=line.strip(),access=body.strip())
    return {op:list(records.values()) for op,records in buckets.items()}

def main():
    obs={**collect(0),**collect(1)}
    counts={op:dict(Counter(o["delta"] for o in records)) for op,records in obs.items()}
    learned={op:max(o["delta"] for o in records) for op,records in obs.items() if records}
    print(counts,learned,flush=True)
    def endpoint(header,side):
        if side==0:
            m=re.search(r"range\(\d+, \w+(?: ([+-]) (\d+))?\)",header)
            op="range"
        else:
            m=re.search(r"; \w+ (?:<=|<) \w+(?: ([+-]) (\d+))?;",header)
            op=re.search(r"; \w+ (<=|<) ",header)[1]
        return None if op not in learned else shift(*m.groups())-learned[op]
    results={}
    for name,suite in (("original",list(probes())),("fresh",list(fresh()))):
        margins=[]
        for pair in suite:
            xs=[endpoint(h,0) for h in pair[0]]
            case=[]
            for arm in alternatives(pair):
                ys=[endpoint(h,1) for h in arm]
                case.append(None if None in xs+ys else [abs(xs[i]-ys[1-i])-abs(xs[i]-ys[i]) for i in (0,1)])
            margins.append(case)
        results[name]=dict(robust=sum(all(ms is not None and min(ms)>0 for ms in c) for c in margins),margins=margins)
    (OUT/"endpoint-index-evidence.json").write_text(json.dumps(dict(counts=counts,estimated=learned,evidence=obs,results=results),indent=2))
    print({s:r["robust"] for s,r in results.items()})

if __name__=="__main__":
    main()
