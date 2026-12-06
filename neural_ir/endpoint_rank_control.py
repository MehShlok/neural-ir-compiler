"""Measure the effect of SVD rank on within-language endpoint retrieval."""
import json
import random
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import numpy as np
from .endpoint_experiment import ROOT, corpus, probes, tokens


def main():
    results=[]
    for side,docs in enumerate(corpus()):
        qs,ks=[],[]
        for py,ja in probes():
            p=py[0].split()[1]
            j=ja[0].split("int ")[1].split()[0]
            var,renamed=(p,j) if side==0 else (j,p)
            pair=(py,ja)[side]
            qs.extend(pair)
            ks.extend(re.sub(r"\b"+var+r"\b",renamed,s) for s in pair)
        reserved={tuple(tokens(s)) for s in qs+ks}
        pool=[s for s in docs if tuple(tokens(s)) not in reserved]
        random.Random(310+side).shuffle(pool)
        v=TfidfVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,ngram_range=(1,2))
        X=v.fit_transform(pool[:700])
        Q,K=v.transform(qs),v.transform(ks)
        for rank in (12,24,48,96,None):
            if rank is None:
                scores=(Q@K.T).toarray()
            else:
                svd=TruncatedSVD(n_components=rank,random_state=41).fit(X)
                scores=normalize(svd.transform(Q))@normalize(svd.transform(K)).T
            margins=[[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,48,2)]
            result=dict(language=("Python","Java")[side],rank=rank,both=sum(min(m)>1e-7 for m in margins),margins=margins)
            results.append(result)
            print(result["language"],rank,result["both"],flush=True)
    (ROOT/"outputs/endpoint-rank-control.json").write_text(json.dumps(results,indent=2))

if __name__=="__main__":
    with threadpool_limits(1):
        main()
