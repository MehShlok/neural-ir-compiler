import json
from unittest.mock import patch
import torch
from threadpoolctl import threadpool_limits
from . import endpoint_followup as exp

def main():
    rows=[]
    for rotate in (False,True):
        x,q=exp.inputs(0,True,rotate)
        y,k=exp.inputs(1,True,rotate)
        for seed in (3,13,23):
            with patch.object(exp.MPOptQAPSolver,"solve",exp.exact_assignment):
                model=exp.WassersteinProcrustes(num_clusters=6,num_restarts=6,batch_size=128,num_iterations=30)
                scores=model.fit(x,y,randomness=seed).similarity(q,k)
            margins=[[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,48,2)]
            rows.append(dict(seed=seed,rotate=rotate,both=sum(min(m)>1e-7 for m in margins),margins=margins))
            print(seed,rotate,rows[-1]["both"],flush=True)
    (exp.OUT/"endpoint-shuffled-context.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":
    with threadpool_limits(1):
        torch.set_num_threads(1)
        main()
