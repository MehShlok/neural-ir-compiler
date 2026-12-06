"""Compare predicted branch edges against exact SSA wiring and native outputs."""
import argparse
import json
import re

from .check_conditional_joins import branch_suite, fixture
from .check_composition import INPUTS, oracle
from .composition_model import Arithmetic, ROOT
from .dependency_induction import fit_transfer
from .origin_selector import OriginSelector
from .structural_region import compile_region


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    seeds = (7,17,29)
    selectors = {f"fit_{s}": OriginSelector.fit(s) for s in seeds}
    # Reverse the fitted preference for recency while retaining identity matching.
    selectors["reverse_recency"] = OriginSelector(selectors["fit_7"].weights * [1,-1])
    suite = branch_suite() + [
        fixture("same-number overwrite","1","if n > 0:\n    a = 3\n    a = 3",
                "if(n>0){a=3; a=3;}", "a", [("a",False,True)]),
        fixture("distinct-number overwrite","1","if n > 0:\n    a = b\n    a = b + n",
                "if(n>0){a=b; a=b+n;}", "a", [("a",False,True)]),
    ]
    # Renames are metamorphic checks, counted separately from distinct structures.
    programs = []
    for title, sources, _ in suite:
        programs.append((title, sources))
        renamed = {lang:re.sub(r"\b(a|b|i)\b",lambda m:{"a":"leftSum","b":"rightSum","i":"stepIndex"}[m[0]],s)
                   for lang,s in sources.items()}
        programs.append((title+" / renamed",renamed))
    model, rule = Arithmetic(), fit_transfer()
    native = oracle([p for _,p in programs],args.java)
    results = []
    for i,(name,sources) in enumerate(programs):
        for language,source in sources.items():
            reference = compile_region(source,language,model,rule=rule)
            truth = native[language][i*len(INPUTS):(i+1)*len(INPUTS)]
            assert [reference.function(n) for n in INPUTS] == truth
            for label, selector in selectors.items():
                compiled = compile_region(source,language,model,rule=rule,selector=selector)
                assert [(j["result"],j["variable"]) for j in compiled.joins] == [
                    (j["result"],j["variable"]) for j in reference.joins]
                errors = [dict(variable=r["variable"],arm=k,reference=r[k],predicted=j[k])
                          for r,j in zip(reference.joins,compiled.joins) for k in ("on_true","on_false")
                          if r[k]!=j[k]]
                outputs=[compiled.function(n) for n in INPUTS]
                results.append(dict(program=name,language=language,method=label,edges=2*len(reference.joins),
                                    wrong_edges=errors,outputs=outputs,correct=sum(a==b for a,b in zip(outputs,truth))))
    summary={}
    for method in selectors:
        rows=[r for r in results if r["method"]==method]
        summary[method]=dict(edges=sum(r["edges"] for r in rows),
                             wrong_edges=sum(len(r["wrong_edges"]) for r in rows),
                             correct_outputs=sum(r["correct"] for r in rows),outputs=len(rows)*len(INPUTS))
    for seed in seeds:
        counts = summary[f"fit_{seed}"]
        assert counts["wrong_edges"] == 0 and counts["correct_outputs"] == counts["outputs"], counts
    equal=[r for r in results if r["method"]=="reverse_recency" and r["program"]=="same-number overwrite"]
    assert all(r["wrong_edges"] and r["correct"]==len(INPUTS) for r in equal)
    report=dict(training_examples_per_seed=400,training_branches=0,inputs=INPUTS,
                parameters={k:v.weights.tolist() for k,v in selectors.items()},summary=summary,results=results)
    (ROOT/"outputs/learned-joins.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
