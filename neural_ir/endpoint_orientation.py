import json
from pathlib import Path
out=Path("outputs")
def analyze(path):
    data=json.loads(path.read_text())
    runs=data["runs"] if isinstance(data,dict) else data
    results=[]
    for r in runs:
        margins=r.get("margins") or [c["margins"] for c in r["cases"]]
        orientation=[a+b for a,b in margins]
        results.append(dict(method=r["method"],seed=r.get("seed"),step=r.get("step"),
                            both=r["both"],oriented=sum(x>1e-7 for x in orientation),
                            reversed=sum(x< -1e-7 for x in orientation),cases=len(margins)))
    return results
def main():
    paths=[out/"endpoint-results.json",*sorted(out.glob("endpoint-followup-*.json"))]
    results={p.name:analyze(p) for p in paths}
    (out/"endpoint-orientation.json").write_text(json.dumps(results,indent=2))
    for p,rows in results.items():
        print(p,[(r["method"],r["step"],r["oriented"]) for r in rows])
if __name__=="__main__":
    main()
