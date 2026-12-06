"""Counter spelling controls on frozen raw encoders and independently refit encoders."""
import hashlib
import json
import random
import re
from unittest.mock import patch
import torch
from threadpoolctl import threadpool_limits
from .endpoint_experiment import ROOT, Encoder, corpus, probes, tokens, exact_assignment, MPOptQAPSolver, WassersteinProcrustes

def canonical(s, side):
    pattern = (r"^for\s+(\w+)\s+in\b", r"^for\s*\(\s*int\s+([A-Za-z_$][\w$]*)\s*=")[side]
    match = re.search(pattern, s)
    if match is None:
        return s
    return " ".join("LOCAL_COUNTER" if t == match[1] else t for t in tokens(s))

def metric(scores):
    vals=[[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,48,2)]
    return dict(both=sum(min(v)>1e-7 for v in vals),correct=sum(d>1e-7 for v in vals for d in v),margins=vals)

def main():
    results={}
    clouds=[]
    evals=[]
    for side,docs in enumerate(corpus()):
        pairs=list(probes())
        raw=[s for pair in pairs for s in pair[side]]
        renamed=[]
        for py,ja in pairs:
            pyname=py[0].split()[1]
            jname=ja[0].split("int ")[1].split()[0]
            old,new=(pyname,jname) if side==0 else (jname,pyname)
            renamed.extend(re.sub(r"\b"+old+r"\b",new,s) for s in (py,ja)[side])
        reserved={tuple(tokens(s)) for s in raw+renamed}
        pool=[s for s in docs if tuple(tokens(s)) not in reserved]
        random.Random(310+side).shuffle(pool)
        enc=Encoder(pool[:700])
        q=enc(raw)
        results[str(side)+"_unchanged"]=metric(q @ q.T)
        results[str(side)+"_renamed"]=metric(q @ enc(renamed).T)
        # Prevent canonicalization from reintroducing exact normalized probe texts.
        avoid={tuple(tokens(canonical(s,side))) for s in raw}
        pool=[s for s in docs if tuple(tokens(canonical(s,side))) not in avoid]
        sample=random.Random(101+side).sample(pool,1200)
        for name,func in (("raw",lambda s:s),("canonical",lambda s:canonical(s,side))):
            train=[func(s) for s in sample]
            enc=Encoder(train)
            clouds.append((name,enc(train)))
            evals.append(enc([func(s) for s in raw]))
    for i in range(2):
        for seed in (3,13,23):
            model=WassersteinProcrustes(num_clusters=6,num_restarts=6,batch_size=128,num_iterations=30)
            with patch.object(MPOptQAPSolver,"solve",exact_assignment):
                model.fit(clouds[i][1],clouds[i+2][1],randomness=seed)
            results[f"{clouds[i][0]}_{seed}"]=metric(model.similarity(evals[i],evals[i+2]))
    (ROOT/"outputs/endpoint-counter-control.json").write_text(json.dumps(results,indent=2))
    print({key:r["both"] for key,r in results.items()})

if __name__=="__main__":
    with threadpool_limits(1):
        torch.set_num_threads(1)
        main()
