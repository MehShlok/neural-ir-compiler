"""Control for the effect of learning the two coordinate systems separately."""
import json
import random
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from threadpoolctl import threadpool_limits
from neural_ir.endpoint_experiment import ROOT, corpus, probes, tokens
from neural_ir.endpoint_spellings import alternatives

def main():
    pairs=list(probes())
    samples=[]
    for side, docs in enumerate(corpus()):
        held=[s for p in pairs for arm in ([p[0]] if side==0 else alternatives(p)) for s in arm]
        reserved={tuple(tokens(s)) for s in held}
        pool=[d for d in docs if tuple(tokens(d)) not in reserved]
        samples.extend(random.Random(101+side).sample(pool,1200))
    vec=TfidfVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,ngram_range=(1,2))
    train=vec.fit_transform(samples)
    queries=vec.transform([s for p in pairs for s in p[0]])
    result=[]
    for rank in (24,48,None):
        svd=TruncatedSVD(n_components=rank,random_state=41).fit(train) if rank else None
        q=normalize(svd.transform(queries)) if svd else queries
        for arm in range(3):
            k=vec.transform([s for p in pairs for s in alternatives(p)[arm]])
            k=normalize(svd.transform(k)) if svd else k
            scores=q@k.T
            m=np.array([[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,48,2)])
            result.append(dict(rank=rank,arm=arm,both=int((m>1e-7).all(1).sum()),ties=int((abs(m)<=1e-7).sum()),margins=m.tolist()))
    (ROOT/"outputs/endpoint-pooled.json").write_text(json.dumps(result,indent=2))
    print([(r["rank"],r["arm"],r["both"]) for r in result])
if __name__=="__main__":
    with threadpool_limits(1):
        main()
