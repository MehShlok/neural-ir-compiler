"""Cross-check inferred loop state, output, interventions and numeric domains."""
import argparse
import json
from .check_composition import CASES, INPUTS, oracle, snippets
from .composition_model import Arithmetic, ROOT
from .dependency_induction import fit_transfer
from .structural_region import compile_region


def case(name, initial, updates, out, expected):
    sources = {}
    for lang in ("Python","Java"):
        java=lang=="Java"
        names=set()
        def stmt(key,expr):
            decl="int " if java and key not in names else ""
            names.add(key)
            return f"{decl}{key} = {expr}" + (";" if java else "")
        lines=[stmt(k,e) for k,e in initial]
        lines.append("for (int i=0; i<n; i++) {" if java else "for i in range(0,n):")
        lines.extend("    "+stmt(k,e) for k,e in updates)
        if java:
            lines.append("}")
        lines.append(f"System.out.println({out});" if java else f"print({out})")
        sources[lang]="\n".join(lines)
    return name,sources,tuple(sorted(expected))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java",default="java")
    args=parser.parse_args()
    suite=[(c[0],snippets(c),("total",)) for c in CASES]
    suite += [
        case("Fibonacci swap",[("a","0"),("b","1")],[("old","a"),("a","b"),("b","old+b")],"a",["a","b"]),
        case("Three-stage delay",[("a","1"),("b","2"),("c","3")],[("a","b"),("b","c"),("c","c+i")],"a",["a","b","c"]),
        case("Dead recurrence",[("a","0"),("dead","8")],[("dead","dead+i"),("a","a+1")],"a",["a"]),
        case("Zero carried values",[("seed","5")],[("t","seed*i")],"seed",[]),
        case("Exit-only write",[("last","-1")],[("last","i")],"last",["last"]),
        case("Two live outputs",[("a","1"),("b","2")],[("a","a+i"),("b","b*a")],"a+b",["a","b"]),
        case("Overwritten temporary",[("a","1"),("t","3")],[("t","i"),("a","a+t")],"a",["a"]),
        case("Overflow distinguishes languages",[("a","1073741824")],[("a","a*2")],"a",["a"])]
    truth=oracle([source for _,source,_ in suite],args.java)
    model=Arithmetic()
    rule=fit_transfer()
    report={"rule_training":"straight-line symbolic substitution", "observed_boolean_patterns":len(rule),
            "inputs":INPUTS,"cases":[]}
    for i,(name,source,expected) in enumerate(suite):
        row={"name":name,"state":expected,"languages":{}}
        for lang,text in source.items():
            native=truth[lang][i*len(INPUTS):(i+1)*len(INPUTS)]
            baseline=compile_region(text,lang,model)
            predicted=compile_region(text,lang,model,rule=rule)
            assert baseline.state==predicted.state==expected
            for arm in (baseline,predicted):
                assert [arm.function(n) for n in INPUTS]==native,(name,lang)
            # Keep only the first variable as a matched one-slot control.
            one=compile_region(text,lang,model,rule=rule,drop=expected[1:])
            row["languages"][lang]=dict(exact=len(INPUTS),one_slot_errors=sum(one.function(n)!=y for n,y in zip(INPUTS,native)))
            if name.startswith("Overflow"):
                row["languages"][lang]["n2"]=predicted.function(2)
        report["cases"].append(row)
    (ROOT/"outputs/structural-region.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Cases",len(suite),"native comparisons per arm",2*len(INPUTS)*len(suite),
          "one-slot errors",sum(v["one_slot_errors"] for row in report["cases"] for v in row["languages"].values()))
    print(report["cases"][-1])

if __name__=="__main__":
    main()
