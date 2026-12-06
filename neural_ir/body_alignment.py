"""Align by predicting a common vocabulary of nearby source tokens."""
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from .endpoint_followup import documents, OUT
from .endpoint_experiment import probes, tokens
from .endpoint_spellings import alternatives


def fresh():
    for start in (2,3,5):
        for counter in ("cursor","slot"):
            for bound in ("capacity","width","count","last"):
                py=[f"for {counter} in range({start}, {bound}{edit}):" for edit in (""," + 1")]
                ja=[f"for (int pos = {start}; pos {op} {bound}; pos++) {{" for op in ("<","<=")]
                yield py,ja


def collect(side,reserved):
    pattern=re.compile((r"^\s*for\s+\w+\s+in\s+",r"^\s*for\s*\(")[side])
    bank={}
    for doc in documents(side):
        lines=doc.splitlines()
        for i,line in enumerate(lines):
            if pattern.match(line) and line.strip().endswith((":","{")[side]):
                h=line.strip()
                if tuple(tokens(h)) not in reserved:
                    bank.setdefault(h," ".join(lines[i+1:i+4]))
    return sorted(bank.items())


def run():
    suites={"original":list(probes()),"fresh":list(fresh())}
    source=[]
    for side in (0,1):
        held={tuple(tokens(s)) for suite in suites.values() for p in suite
              for arm in ([p[0]] if side==0 else alternatives(p)) for s in arm}
        source.append(collect(side,held))
    rows=[]
    for seed in (3,13,23):
        train=[]
        valid=[]
        for side,bank in enumerate(source):
            indices=np.random.default_rng(seed+100*side).permutation(len(bank))
            train.append([bank[i] for i in indices[:1200]])
            valid.append([bank[i] for i in indices[1200:1320]])
        counts=[Counter(t for _,b in docs for t in set(tokens(b))) for docs in train]
        shared=sorted(t for t in counts[0].keys() & counts[1].keys() if min(c[t] for c in counts)>=5)
        targets=TfidfVectorizer(analyzer=tokens,vocabulary=shared,lowercase=False).fit([b for docs in train for _,b in docs])
        for shuffled in (False,True):
            models=[]
            context_skill=[]
            for side,docs in enumerate(train):
                enc=TfidfVectorizer(analyzer="word",tokenizer=tokens,token_pattern=None,lowercase=False,ngram_range=(1,2))
                x=enc.fit_transform([h for h,_ in docs])
                y=targets.transform([b for _,b in docs]).toarray()
                mean=y.mean(0)
                fit_y=np.roll(y,601,axis=0) if shuffled else y
                reg=Ridge(alpha=1.0,solver="lsqr").fit(x,fit_y)
                models.append((enc,reg,mean))
                actual=targets.transform([b for _,b in valid[side]]).toarray()
                pred=reg.predict(enc.transform([h for h,_ in valid[side]]))
                context_skill.append(float(1-np.sum((actual-pred)**2)/np.sum((actual-mean)**2)))
            def embed(side,strings):
                enc,reg,mean=models[side]
                return normalize(reg.predict(enc.transform(strings))-mean)
            for suite,pairs in suites.items():
                q=embed(0,[s for p in pairs for s in p[0]])
                margins=[]
                for arm in range(3):
                    k=embed(1,[s for p in pairs for s in alternatives(p)[arm]])
                    scores=q@k.T
                    margins.append([[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,len(q),2)])
                m=np.array(margins)
                assert m.shape==(3,24,2) and np.isfinite(m).all()
                passed=(m>1e-7).all(2)
                rows.append(dict(seed=seed,shuffled=shuffled,suite=suite,shared_tokens=len(shared),validation_r2=context_skill,
                                 by_spelling=passed.sum(1).tolist(),all_spellings=int(passed.all(0).sum()),margins=margins))
                print(seed,shuffled,suite,rows[-1]["by_spelling"],rows[-1]["all_spellings"],flush=True)
    (OUT/"body-prediction-results.json").write_text(json.dumps(rows,indent=2))
if __name__=="__main__":
    with threadpool_limits(1):
        run()

