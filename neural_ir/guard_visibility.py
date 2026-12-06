"""Control for the visibility of the Python guard using a shared raw lexical space."""
import json
import random
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.feature_extraction.text import TfidfVectorizer
from .endpoint_experiment import corpus,probes,tokens,ROOT
from .endpoint_spellings import alternatives
from .body_alignment import fresh

def guard(pair):
    headers=pair[0]
    var=headers[0].split()[1]
    bound=headers[0].split(", ")[1].split(")")[0]
    return [f"while {var} {op} {bound}:" for op in ("<","<=")]

def main():
    suites={"original":list(probes()),"fresh":list(fresh())}
    docs=[]
    for side,raw in enumerate(corpus()):
        held=[s for suite in suites.values() for p in suite for arm in ([p[0],guard(p)] if side==0 else alternatives(p)) for s in arm]
        reserved={tuple(tokens(s)) for s in held}
        docs+=random.Random(101+side).sample([s for s in raw if tuple(tokens(s)) not in reserved],1200)
    v=TfidfVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,ngram_range=(1,2)).fit(docs)
    rows=[]
    for suite,pairs in suites.items():
        for explicit in (False,True):
            q=v.transform([s for p in pairs for s in (guard(p) if explicit else p[0])])
            margins=[]
            for arm in range(3):
                k=v.transform([s for p in pairs for s in alternatives(p)[arm]])
                scores=(q@k.T).toarray()
                margins.append([[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,q.shape[0],2)])
            passed=(np.array(margins)>1e-7).all(2)
            rows.append(dict(suite=suite,explicit=explicit,by_spelling=passed.sum(1).tolist(),robust=int(passed.all(0).sum()),margins=margins))
    (ROOT/"outputs/guard-visibility.json").write_text(json.dumps(rows,indent=2))
    print([(r["suite"],r["explicit"],r["by_spelling"],r["robust"]) for r in rows])
if __name__=="__main__":
    main()

