import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
out=Path("outputs")
r=json.loads((out/"endpoint-equivalent-spellings-48.json").read_text())
fig,axes=plt.subplots(3,1,figsize=(10,4.5),sharex=True,layout="constrained")
fig.suptitle("Endpoint matches across equivalent Java spellings (48 dimensions)",fontsize=14)
for ax,seed in zip(axes,(3,13,23)):
    a=np.array([x["margins"] for x in r if x["seed"]==seed])
    passed=(a>1e-7).all(axis=2)
    ax.imshow(passed,aspect="auto",cmap=ListedColormap(["#e7ebef","#0a7968"]),vmin=0,vmax=1,interpolation="nearest")
    ax.set_yticks([0,1,2],["< versus <=","add one","subtract one"])
    ax.set_ylabel(f"Seed {seed}")
    for x in (7.5,15.5):
        ax.axvline(x,color="white",lw=2)
axes[-1].set_xticks(np.arange(24),np.arange(1,25),fontsize=8)
axes[-1].set_xlabel("Probe case (green = both endpoint queries retrieved correctly)")
fig.savefig(out/"endpoint-rewrites-48.png",dpi=160)
