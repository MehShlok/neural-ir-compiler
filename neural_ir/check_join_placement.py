"""Evaluate executable join placement against hand-audited sites and native traces."""
import argparse
import json
import re

import numpy as np

from .check_composition import INPUTS, oracle
from .check_conditional_joins import branch_suite, fixture
from .composition_model import Arithmetic, ROOT
from .dependency_induction import fit_transfer
from .join_placement import Placement, fit_gate
from .origin_selector import OriginSelector
from .structural_region import compile_region


def suite():
    # Expected live variables per arm reconvergence, inner exits first.
    cases = [(title, src, groups) for (title, src, _),groups in zip(branch_suite(),
             ([["a"]], [["a"]], [["a","b"]], [["a","b"]], [["a","b"],["a","b"]]))]
    def add(title,py,java,out,groups):
        name,src,_ = fixture(title,"1",py,java,out,[])
        cases.append((name,src,groups))
    add("overwrite before use","if n > 0:\n    a = b\na = n + 1",
        "if(n>0) a=b; a=n+1;", "a",[[]])
    add("one live one dead","if n > 0:\n    a = b+n\n    b = n\nb = 1",
        "if(n>0){a=b+n; b=n;} b=1;", "a",[["a"]])
    add("transitive read then kill","if n > 0:\n    a = n\nb = a*a\na = 0",
        "if(n>0) a=n; b=a*a; a=0;", "b",[["a"]])
    add("equal numeric values","if n > 0:\n    a = 3","if(n>0) a=3;", "a",[["a"]])
    add("dead then live exits","if n > 0:\n    b = n\nb = 7\nif n < 0:\n    a = b",
        "if(n>0)b=n; b=7; if(n<0)a=b;", "a",[[],["a"]])
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java",default="java")
    args=parser.parse_args()
    rule, model = fit_transfer(), Arithmetic()
    selector = OriginSelector.fit(7)
    gates={f"seed_{seed}":fit_gate(seed) for seed in (7,17,29)}
    gates.update(exact_rule=np.array([-1.5,1.,1.]), no_joins=np.array([-1.,0,0]), distinct_only=np.array([-.5,1.,0.]))
    cases=[]
    for title,source,groups in suite():
        cases.append((title,source,groups))
        aliases={"a":"leftSum","b":"rightSum","i":"stepIndex"}
        renamed={lang:re.sub(r"\b(a|b|i)\b",lambda m:aliases[m[0]],s) for lang,s in source.items()}
        cases.append((title+" / renamed",renamed,[[aliases[k] for k in g] for g in groups]))
    native=oracle([source for _,source,_ in cases],args.java)
    summary={}
    for label,weights in gates.items():
        totals=dict(true_joins=0,false_joins=0,missed_joins=0,true_skips=0,correct_outputs=0,outputs=0)
        for i,(title,source,groups) in enumerate(cases):
            for lang,text in source.items():
                gate=Placement(weights)
                program=compile_region(text,lang,model,rule=rule,selector=selector,placement=gate)
                sites=list(gate.sites.values())
                assert len(sites)==len(groups)
                expected={(site,k) for site,keys in zip(sites,groups) for k in keys}
                actual=gate.kept
                candidates={(site,k) for site,k,_ in gate.decisions}
                assert expected<=candidates
                totals["true_joins"]+=len(actual & expected)
                totals["false_joins"]+=len(actual-expected)
                totals["missed_joins"]+=len(expected-actual)
                totals["true_skips"]+=len(candidates-(actual|expected))
                assert len(program.joins)==len(actual)
                predictions=[program.function(n) for n in INPUTS]
                truth=native[lang][i*len(INPUTS):(i+1)*len(INPUTS)]
                totals["correct_outputs"]+=sum(x==y for x,y in zip(predictions,truth))
                totals["outputs"]+=len(truth)
                if label.startswith("seed") or label=="exact_rule":
                    assert actual==expected,(title,lang,actual,expected)
                    assert predictions==truth,(title,lang,predictions,truth)
        summary[label]=totals
    assert summary["no_joins"]["correct_outputs"]<summary["no_joins"]["outputs"]
    assert summary["distinct_only"]["false_joins"]>0
    report=dict(training_examples_per_seed=400,features=["bias","distinct incoming identities","live at boundary"],
                weights={k:v.tolist() for k,v in gates.items()},results=summary,
                hand_audited_sites={title:groups for title,_,groups in suite()},inputs=INPUTS)
    (ROOT/"outputs/join-placement.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(summary))

if __name__=="__main__":
    main()
