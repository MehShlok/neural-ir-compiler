"""Compare mathematically equivalent Java endpoint spellings on the same frozen map."""
import json
import random
from unittest.mock import patch
import torch
from threadpoolctl import threadpool_limits
from sklearn.decomposition import TruncatedSVD
from neural_ir.endpoint_experiment import (ROOT, corpus, probes, tokens, Encoder, WassersteinProcrustes,
                                  MPOptQAPSolver, exact_assignment)


def alternatives(pair):
    py, ja = pair
    left, right = ja
    bound = left.split(" < ")[1].split(";")[0]
    return [ja, [left, left.replace(" < "+bound+";", " < "+bound+" + 1;")],
            [right.replace(" <= "+bound+";", " <= "+bound+" - 1;"), right]]


def main():
    pairs=list(probes())
    trains=[]
    encoders=[]
    for side, raw in enumerate(corpus()):
        held=[s for pair in pairs for arm in ([pair[0]] if side==0 else alternatives(pair)) for s in arm]
        reserved={tuple(tokens(s)) for s in held}
        pool=[s for s in raw if tuple(tokens(s)) not in reserved]
        sample=random.Random(101+side).sample(pool,1200)
        enc=Encoder(sample)
        enc.svd=TruncatedSVD(n_components=48,random_state=41).fit(enc.vectorizer.transform(sample))
        encoders.append(enc)
        trains.append(enc(sample))
    q=encoders[0]([s for p in pairs for s in p[0]])
    rows=[]
    for seed in (3,13,23):
        m=WassersteinProcrustes(num_clusters=6,num_restarts=6,batch_size=128,num_iterations=30)
        with patch.object(MPOptQAPSolver,"solve",exact_assignment):
            m.fit(*trains,randomness=seed)
        for arm,name in enumerate(("comparison","plus_one","minus_one")):
            candidates=[s for p in pairs for s in alternatives(p)[arm]]
            scores=m.similarity(q,encoders[1](candidates))
            margins=[[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,48,2)]
            rows.append(dict(seed=seed,arm=name,margins=margins,both=sum(min(v)>1e-7 for v in margins)))
    (ROOT/"outputs/endpoint-equivalent-spellings-48.json").write_text(json.dumps(rows,indent=2))
    print([(r["seed"],r["arm"],r["both"]) for r in rows])

if __name__=="__main__":
    with threadpool_limits(1):
        torch.set_num_threads(1)
        main()

