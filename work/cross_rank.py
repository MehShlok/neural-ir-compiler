import json,random
from unittest.mock import patch
import torch
from threadpoolctl import threadpool_limits
from sklearn.decomposition import TruncatedSVD
from neural_ir.endpoint_experiment import ROOT,probes,tokens,Encoder,corpus,MPOptQAPSolver,exact_assignment,WassersteinProcrustes
with threadpool_limits(1):
 torch.set_num_threads(1)
 docs=corpus()
 pairs=list(probes())
 result=[]
 for rank in (12,24,48,96):
  train=[]; queries=[]
  for side in range(2):
   ss=[s for p in pairs for s in p[side]]
   reserved={tuple(tokens(s)) for s in ss}
   pool=[s for s in docs[side] if tuple(tokens(s)) not in reserved]
   sample=random.Random(101+side).sample(pool,1200)
   enc=Encoder(sample)
   enc.svd=TruncatedSVD(n_components=rank,random_state=41).fit(enc.vectorizer.transform(sample))
   train.append(enc(sample)); queries.append(enc(ss))
  for seed in (3,13,23):
   model=WassersteinProcrustes(num_clusters=6,num_restarts=6,batch_size=128,num_iterations=30)
   with patch.object(MPOptQAPSolver,"solve",exact_assignment):
    scores=model.fit(*train,randomness=seed).similarity(*queries)
   margins=[[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,48,2)]
   result.append(dict(rank=rank,seed=seed,both=sum(min(v)>1e-7 for v in margins),margins=margins))
 (ROOT/"outputs/endpoint-cross-rank.json").write_text(json.dumps(result,indent=2))
 print([(r["rank"],r["seed"],r["both"]) for r in result])
