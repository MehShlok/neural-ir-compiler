"""Train on generated Python and score control-flow edges and native path traces."""
import argparse
import ast
from collections import Counter
import json
import operator
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from .composition_model import ROOT
from .source_paths import lex, PathRanker

INPUTS = (-2,0,1,2,4)
WRITES = ("a = a + b","a = a - i","b = a + 1","b = b - i","a = b + i")
GUARDS = ("i < 2","a != b","n > i","a >= 0","b == i")


def make(rng, depth):
    def body(level):
        nodes=[]
        for _ in range(rng.randint(1,2)):
            if level and rng.random()<.65:
                nodes.append(("if",rng.choice(GUARDS),body(level-1),body(level-1) if rng.random()<.65 else []))
            else:
                nodes.append(("assign",rng.choice(WRITES),[],[]))
        return nodes
    op=lambda text: ("assign",text,[],[])
    return [op("a = 1"),op("b = 3"),op("i = 0"),
            ("while","i < n",body(depth)+[op("i = i + 1")],[]),
            *body(min(1,depth)),("print","a + b",[],[])]


def shape(block):
    return tuple((kind,shape(t),shape(f)) for kind,_,t,f in block)


def render(block,lang,indent_width=4):
    """Construct an independent static oracle while rendering source for the learner."""
    lines, numbered, seen = [],[],set()
    java=lang=="Java"
    def emit(seq, depth):
        result=[]
        def line(text):
            lines.append(" "*(indent_width*depth)+text)
        for kind,text,yes,no in seq:
            i=len(numbered)
            numbered.append((kind,text))
            if kind in ("if","while"):
                line(f"{kind} ({text}) {{" if java else f"{kind} {text}:")
                left=emit(yes,depth+1)
                if java: line("}")
                right=[]
                if no:
                    numbered.append(("else",""))
                    line("else {" if java else "else:")
                    right=emit(no,depth+1)
                    if java: line("}")
            else:
                left,right=[],[]
                if kind=="assign":
                    key=text.split()[0]
                    line(("int " if java and key not in seen else "")+text+(";" if java else ""))
                    seen.add(key)
                else:
                    line(f"System.out.println({text});" if java else f"print({text})")
            result.append((i,kind,left,right))
        return result
    layout=emit(block,0)
    graph={}
    def wire(seq,follow):
        for i,kind,t,f in reversed(seq):
            if kind in ("while","if"):
                graph[i,"true"]=wire(t,i if kind=="while" else follow)
                graph[i,"false"]=wire(f,follow)
            else: graph[i,"next"]=follow
            follow=i
        return follow
    wire(layout,len(numbered))
    return "\n".join(lines),graph,numbered+[("halt","")]


def instrument(src,lang):
    # Independent native observations: record each executed statement and guard outcome.
    out=[]; i=0
    for raw in src.splitlines():
        s=raw.strip()
        space=raw[:len(raw)-len(raw.lstrip())]
        if s=="}":
            out.append(raw);continue
        if s.startswith(("while ","if ")):
            kind,cond=s.split(" ",1)
            if lang=="Java":
                out.append(f"{space}{kind} (guard({i}, {cond[1:-3]})) {{")
            else:
                out.append(f"{space}{kind} guard({i}, {cond[:-1]}):")
        elif s.startswith("else"):
            out.append(raw)
        else:
            prefix='System.out.println' if lang=="Java" else 'print'
            out.append(f'{space}{prefix}("s{i}")'+(";" if lang=="Java" else ""))
            out.append(raw)
        i+=1
    return "\n".join(out)


def oracle(programs,lang,java):
    snippets=[instrument(p[lang][0],lang) for p in programs]
    if lang=="Python":
        src=['def guard(i,b):\n print(f"g{i}:{int(b)}")\n return b']
        for snippet in snippets:
            for n in INPUTS:src.extend([f"n={n}",snippet,'print("|")'])
        text=subprocess.check_output([sys.executable,"-"],input="\n".join(src),text=True)
    else:
        methods=["static boolean guard(int i,boolean b){System.out.println(\"g\"+i+\":\"+(b?1:0));return b;}"]
        calls=[]
        for i,s in enumerate(snippets):
            methods.append(f"static void f{i}(int n){{\n{s}\n}}")
            calls.extend(f'f{i}({n});System.out.println("|");' for n in INPUTS)
        scratch=ROOT/"work"
        scratch.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=scratch,suffix=".java",delete_on_close=False) as f:
            f.close()
            path=Path(f.name)
            path.write_text("class PathCheck {\n"+"\n".join(methods)+"\npublic static void main(String[] args){"+
                            "".join(calls)+"}}")
            text=subprocess.check_output([java,str(path)],text=True)
    chunks=text.strip().split("|")
    assert chunks.pop().strip()=="" and len(chunks)==len(snippets)*len(INPUTS)
    return [c.split() for c in chunks]


def value_function(node):
    # Evaluation is intentionally limited to the benchmark's supplied primitives.
    if isinstance(node, ast.Name):
        return lambda env: env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return lambda env: node.value
    if isinstance(node, ast.BinOp):
        op = {ast.Add:operator.add, ast.Sub:operator.sub}[type(node.op)]
        left,right = value_function(node.left),value_function(node.right)
    elif isinstance(node, ast.Compare) and len(node.ops)==1:
        op = {ast.Lt:operator.lt, ast.Gt:operator.gt, ast.GtE:operator.ge,
              ast.NotEq:operator.ne, ast.Eq:operator.eq}[type(node.ops[0])]
        left,right = value_function(node.left),value_function(node.comparators[0])
    else:
        raise ValueError("Unsupported benchmark expression")
    return lambda env: op(left(env),right(env))


def payloads(rows,lang):
    code=[]
    for row in rows:
        s=row.text
        if row.kind in ("if","while"):
            expr=s.split(" ",1)[1]
            expr=expr[1:-3] if lang=="Java" else expr[:-1]
            code.append(value_function(ast.parse(expr,mode="eval").body))
        elif row.kind=="assign":
            assignment=ast.parse(s.removeprefix("int ").rstrip(";")).body[0]
            code.append((assignment.targets[0].id,value_function(assignment.value)))
        elif row.kind=="print":
            code.append(value_function(ast.parse(s[s.index("(")+1:s.rindex(")")],mode="eval").body))
        else:code.append(None)
    return code


def run(rows,operations,edges,n):
    env={"n":n}; trace=[]; pc=0
    for _ in range(512):
        kind=rows[pc].kind
        if kind=="halt":return trace
        try:
            if kind in ("while","if"):
                cond=operations[pc](env)
                trace.append(f"g{pc}:{int(cond)}")
                arm="true" if cond else "false"
            else:
                arm="next";trace.append(f"s{pc}")
                if kind=="assign":
                    key,expr=operations[pc]
                    env[key]=expr(env)
                elif kind=="print":
                    trace.append(str(operations[pc](env)))
            pc=edges[pc,arm]
        except KeyError:
            return None
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java",default="java")
    args=parser.parse_args()
    rng=random.Random(7)
    used=set(); train=[]
    while len(train)<80:
        tree=make(rng,2); sig=shape(tree)
        if sig in used:continue
        used.add(sig)
        src,edges,_=render(tree,"Python")
        train.append((src,edges))
    models={name:PathRanker().fit(train,lexical_only=lexical)
            for name,lexical in (("static_teacher",False),("source_next_line",True))}
    tests=[]
    for depth in (2,3):
        count=0
        while count<12:
            tree=make(rng,depth); sig=shape(tree)
            if sig in used or (depth==3 and max(r.depth for r in lex(render(tree,"Python")[0],"Python"))<4):continue
            used.add(sig);count+=1
            tests.append({lang:render(tree,lang,2) for lang in ("Python","Java")})
    report={}
    failures=[]
    for lang in ("Python","Java"):
        truth=oracle(tests,lang,args.java)
        for name in (*models,"exact"):
            parts=[Counter(),Counter()]
            for i,p in enumerate(tests):
                src,gold,symbols=p[lang]
                rows=lex(src,lang)
                assert [r.kind for r in rows]==[k for k,_ in symbols]
                predicted=gold if name=="exact" else models[name].predict(rows)
                counts=parts[i//12]
                counts["graphs"]+=1;counts["exact_graphs"]+=int(predicted==gold)
                if lang=="Python" and name=="static_teacher":
                    for (at,arm),dest in gold.items():
                        guess=predicted[at,arm]
                        if guess!=dest:
                            failures.append(dict(program=i, depth_group=2+i//12,
                                statement=at, text=rows[at].text, arm=arm,
                                expected=dest, predicted=guess, source=src))
                counts["edges"]+=len(gold)
                counts["correct_edges"]+=sum(predicted[k]==v for k,v in gold.items())
                ops=payloads(rows,lang)
                for j,n in enumerate(INPUTS):
                    native=truth[i*len(INPUTS)+j]
                    trace=run(rows,ops,predicted,n)
                    counts["runs"]+=1
                    counts["exact_traces"]+=int(trace==native)
                    values=lambda logs:[s for s in logs if s.lstrip("-").isdigit()]
                    counts["exact_output"]+=int(trace is not None and values(trace)==values(native))
            report[f"{lang}/{name}"]=parts
    assert all(s["runs"]==s["exact_traces"] for lang in ("Python","Java") for s in report[f"{lang}/exact"])
    print(json.dumps(report,indent=1))
    (ROOT/"outputs/source-paths.json").write_text(json.dumps(dict(train_python_shapes=80,
        test_shapes_per_depth=12,depths=[2,3],inputs=INPUTS,results=report,
        failed_python_edges=[{k:v for k,v in f.items() if k!="source"} for f in failures],
        failing_sources={str(f["program"]):f["source"] for f in failures}),indent=2)+"\n")

if __name__=="__main__":
    main()
