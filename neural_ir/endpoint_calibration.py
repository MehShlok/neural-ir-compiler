"""Post-hoc balanced-batch calibration. Score centering uses no query labels."""
import json
from pathlib import Path
from statistics import median
from neural_ir.endpoint_experiment import probes

def main():
    pairs=list(probes())
    out=Path("outputs")
    result={}
    for path in sorted(out.glob("endpoint-followup-*.json")):
        rows=[]
        for run in json.loads(path.read_text()):
            # Undo signed margin convention to recover s(<=) - s(<) for both queries.
            preferences=[(-a,b) for a,b in run["margins"]]
            hits=[]
            for i,(exclusive,inclusive) in enumerate(preferences):
                # Calibrate on the other two Python counter names, with different Java
                # keys across cases. Pool alphabetically standardized operator choices.
                others=[value for j,pair in enumerate(preferences) if j//8!=i//8 for value in pair]
                offset=median(others)
                hits.append(exclusive<offset-1e-7 and inclusive>offset+1e-7)
            assert len(hits)==len(pairs)
            rows.append(dict(method=run["method"],step=run["step"],raw=run["both"],calibrated=sum(hits)))
        result[path.name]=rows
    (out/"endpoint-calibration.json").write_text(json.dumps(result,indent=2))
    print(result)
if __name__=="__main__":
    main()
