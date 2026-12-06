"""Train a pooled masked-token encoder from scratch on unpaired source snippets."""
import json
import math
import random
from collections import Counter
from unittest.mock import patch
import torch
from torch import nn
from torch.nn.functional import normalize, cross_entropy
from threadpoolctl import threadpool_limits
from . import endpoint_followup as exp
from .endpoint_experiment import tokens

class Capture:
    def __init__(self,docs): pass
    def __call__(self,docs): return docs

class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embedding=nn.Embedding(vocab,48,padding_idx=0)
        self.position=nn.Embedding(96,48)
        layer=nn.TransformerEncoderLayer(48,4,96,dropout=0.1,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.head=nn.Linear(48,vocab)
    def forward(self,x):
        pos=torch.arange(x.shape[1])
        return self.encoder(self.embedding(x)+self.position(pos),src_key_padding_mask=x.eq(0))

def main():
    with patch.object(exp,"Encoder",Capture):
        py,queries=exp.inputs(0,True)
        ja,keys=exp.inputs(1,True)
    train=py[:1080]+ja[:1080]
    valid=py[1080:]+ja[1080:]
    counts=Counter(t for s in train for t in tokens(s))
    vocab={t:i+3 for i,t in enumerate(sorted(t for t,c in counts.items() if c>=2))}
    def encode(snippets):
        x=torch.zeros(len(snippets),96,dtype=torch.long)
        for i,s in enumerate(snippets):
            ids=[vocab.get(t,1) for t in tokens(s)[:96]]
            x[i,:len(ids)]=torch.tensor(ids)
        return x
    train,valid,q,k=map(encode,(train,valid,queries,keys))
    def mask(x,g):
        m=(torch.rand(x.shape,generator=g)<0.15)&(x>1)
        return x.masked_fill(m,2),m
    v,vm=mask(valid,torch.Generator().manual_seed(331))
    rows=[]
    for seed in (3,13,23):
        torch.manual_seed(seed)
        g=torch.Generator().manual_seed(seed+100)
        model=Model(len(vocab)+3)
        opt=torch.optim.AdamW(model.parameters(),lr=0.0007)
        for step in range(401):
            if step in (0,100,400):
                model.eval()
                with torch.no_grad():
                    def pool(x):
                        h=model(x)
                        return normalize((h*(x!=0).unsqueeze(-1)).sum(1),dim=-1)
                    scores=pool(q)@pool(k).T
                    margins=[[float(scores[i,i]-scores[i,i+1]),float(scores[i+1,i+1]-scores[i+1,i])] for i in range(0,48,2)]
                    loss=float(cross_entropy(model.head(model(v)[vm]),valid[vm]))
                    rows.append(dict(seed=seed,step=step,valid_loss=loss,both=sum(min(m)>1e-7 for m in margins),margins=margins))
                    print(seed,step,loss,rows[-1]["both"],flush=True)
                    target=exp.OUT/"endpoint-masked-encoder.json"
                    temp=target.with_suffix(".tmp")
                    temp.write_text(json.dumps(rows,indent=2))
                    temp.replace(target)
                model.train()
            if step==400: break
            x=train[torch.randint(len(train),(32,),generator=g)]
            z,m=mask(x,g)
            loss=cross_entropy(model.head(model(z)[m]),x[m])
            opt.zero_grad()
            loss.backward()
            opt.step()
if __name__=="__main__":
    with threadpool_limits(1):
        torch.set_num_threads(1)
        main()
