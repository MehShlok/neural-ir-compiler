"""Unpaired same-language control with disjoint header samples and renamed counters."""
import json
import random
import re
from unittest.mock import patch
from threadpoolctl import threadpool_limits
import torch
from .endpoint_experiment import (ROOT, corpus, probes, tokens, Encoder,
                                  WassersteinProcrustes, MPOptQAPSolver, exact_assignment)


def main():
    results=[]
    for side, docs in enumerate(corpus()):
        queries=[]
        candidates=[]
        for pair in probes():
            h=pair[side][0]
            name=h.split()[1] if side==0 else h.split("int ")[1].split()[0]
            other=pair[1][0].split("int ")[1].split()[0] if side==0 else pair[0][0].split()[1]
            queries.extend(pair[side])
            candidates.extend(re.sub(r"\b"+name+r"\b",other,s) for s in pair[side])
        reserved={tuple(tokens(s)) for s in queries+candidates}
        pool=[d for d in docs if tuple(tokens(d)) not in reserved]
        random.Random(310+side).shuffle(pool)
        first,second=pool[:700],pool[700:1400]
        assert len(second)==700 and set(first).isdisjoint(second)
        a,b=Encoder(first),Encoder(second)
        x,y=a(first),b(second)
        q,k=a(queries),b(candidates)
        for seed in (3,13,23):
            with patch.object(MPOptQAPSolver,"solve",exact_assignment):
                model=WassersteinProcrustes(num_clusters=6,num_restarts=6,batch_size=128,num_iterations=30)
                scores=model.fit(x,y,randomness=seed).similarity(q,k)
            margins=[[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,48,2)]
            results.append(dict(language=["Python","Java"][side],seed=seed,both=sum(min(m)>1e-7 for m in margins),margins=margins))
    (ROOT/"outputs/endpoint-same-language.json").write_text(json.dumps(results,indent=2))
    print([(r["language"],r["seed"],r["both"]) for r in results])

if __name__=="__main__":
    with threadpool_limits(1):
        torch.set_num_threads(1)
        main()
