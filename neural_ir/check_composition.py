"""Fit without reduction programs, compile unseen compositions, compare with native execution."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .composition import lower
from .composition_model import Arithmetic, ROOT

INPUTS=(-5,-2,-1,0,1,2,3,5,9)
# (title, start, seed, inclusive end, update expression, compound assignment)
CASES=(
    ("Sum of squares",1,0,True,"i * i","+="),
    ("Sum of cubes",1,0,True,"i * i * i","+="),
    ("Product of shifted counters",1,1,True,"i + 1","*="),
    ("Subtract squared differences",-2,7,False,"(i - 2) * (i - 2)","-="),
    ("Sum adjacent products",0,3,False,"i * (i + 1)","+="),
    ("Nested noncommutative update",0,1,True,"i - (total * 2)","="),
    ("Carry plus runtime input",-2,4,False,"total + (n - i) * 2","="),
    ("Double through a temporary",0,2,True,"total + i","+="),
)


def snippets(case):
    title,start,seed,inclusive,expr,update=case
    if title=="Double through a temporary":
        pybody=f"part = {expr}\n    total {update} part"
        jbody=f"int part = {expr};\n    total {update} part;"
    else:
        pybody=f"total {update} {expr}"
        jbody=f"total {update} {expr};"
    py=f"total = {seed}\nfor i in range({start}, {'n + 1' if inclusive else 'n'}):\n    {pybody}\nprint(total)"
    ja=f"int total = {seed};\nfor (int i = {start}; i {'<=' if inclusive else '<'} n; i++) {{\n    {jbody}\n}}\nSystem.out.println(total);"
    return {"Python":py,"Java":ja}


def oracle(programs,java):
    py=[]
    methods=[]
    calls=[]
    for i,program in enumerate(programs):
        for n in INPUTS:
            py.append(f"n={n}\n"+program["Python"])
            calls.append(f"p{i}({n});")
        methods.append(f"static void p{i}(int n){{\n"+program["Java"]+"\n}")
    python=subprocess.check_output([sys.executable,"-"],input="\n".join(py),text=True)
    scratch=ROOT/"work"
    scratch.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=scratch,suffix=".java",delete_on_close=False) as f:
        f.close()
        path=Path(f.name)
        path.write_text("class Native {\n"+"\n".join(methods)+"\npublic static void main(String[] args){"+
                        "".join(calls)+"}}")
        jvm=subprocess.check_output([java,str(path)],text=True)
    return {lang:list(map(int,trace.splitlines())) for lang,trace in (("Python",python),("Java",jvm))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java",default="java")
    args=parser.parse_args()
    programs=[snippets(case) for case in CASES]
    native=oracle(programs,args.java)
    report={"inputs":INPUTS,"families":[c[0] for c in CASES],"training_reduction_programs":0,"arms":{}}
    browser=[]
    for use_examples in (False,True):
        model=Arithmetic(examples=use_examples)
        mode="example_derived_rules" if use_examples else "source_only_primitive_readout"
        totals={lang:0 for lang in native}
        swaps=0
        yield_swaps=0
        for i,program in enumerate(programs):
            fixture={"name":CASES[i][0],"source":program,"plans":{}}
            for lang,source in program.items():
                ir=lower(source,lang,model)
                offsets=slice(i*len(INPUTS),(i+1)*len(INPUTS))
                expected=native[lang][offsets]
                actual=[ir.run(n,model) for n in INPUTS]
                assert actual==expected,(lang,source,actual,expected)
                totals[lang]+=len(actual)
                fixture["plans"][lang]=asdict(ir)
                # Replace every multiplication vector with addition, keeping the graph.
                changed=tuple((op[0],model.vector("+"),*op[2:])
                              if op[0]=="apply" and op[1]==model.vector("*") else op for op in ir.body.ops)
                modified=replace(ir,body=replace(ir.body,ops=changed))
                swaps+=sum(modified.run(n,model)!=y for n,y in zip(INPUTS,expected))
                no_carry=replace(ir,body=replace(ir.body,result=2))
                yield_swaps+=sum(no_carry.run(n,model)!=y for n,y in zip(INPUTS,expected))
            if use_examples:
                browser.append(fixture)
        assert swaps and yield_swaps
        report["arms"][mode]=dict(exact=totals,swapped_vector_mismatches=swaps,discarded_update_mismatches=yield_swaps)
    report["numeric_examples_per_operation"]=model.counts
    fixture=dict(programs=browser,decoder=model.decoder.tolist())
    (ROOT/"docs/composition-data.js").write_text("const compositionData = "+json.dumps(fixture)+";\n")
    (ROOT/"outputs/composition-results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__=="__main__":
    main()
