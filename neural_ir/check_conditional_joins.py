"""Check branch joins on native outputs, independent wiring expectations and interventions."""
import argparse
import json
from textwrap import indent

from .check_composition import INPUTS, oracle
from .composition_model import Arithmetic, ROOT
from .dependency_induction import fit_transfer
from .structural_region import compile_region


def fixture(title, bound, py, java, out, joins):
    return title, {
        "Python": f"a = 3\nb = 7\nfor i in range(0, {bound}):\n{indent(py, '    ')}\nprint({out})",
        "Java": f"int a=3; int b=7; for (int i=0; i<{bound}; i++) {{ {java} }} System.out.println({out});",
    }, joins


def branch_suite():
    # Each expected join identifies whether each edge should reuse its incoming value.
    return [
        fixture("guarded copy then use", "1", "if n > 0:\n    a = b\nb = a * 2",
                "if (n > 0) a=b; b=a*2;", "b", [("a", False, True)]),
        fixture("distinct assignments", "1", "if n < 2:\n    a = b + n\nelse:\n    a = b - n",
                "if(n<2) a=b+n; else a=b-n;", "a", [("a", False, False)]),
        fixture("different branch targets", "n", "if i < 2:\n    b = a + b\nelse:\n    a = b - a",
                "if(i<2){b=a+b;}else{a=b-a;}", "a+b", [("a", True, False), ("b", False, True)]),
        fixture("sequential writes in one arm", "4", "if i == n:\n    a = b\n    b = a + 2\na = a + b",
                "if(i==n){a=b; b=a+2;} a=a+b;", "a", [("a", False, True), ("b", False, True)]),
        fixture("nested joins", "n", "if i >= 1:\n    if a != b:\n        a = b + i\n    else:\n        b = a * 2\nelse:\n    b = a",
                "if(i>=1){if(a!=b){a=b+i;}else{b=a*2;}}else{b=a;}", "a-b",
                [("a", False, True), ("b", True, False), ("a", False, True), ("b", False, False)]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    suite = branch_suite()
    rule, model = fit_transfer(), Arithmetic()
    # Freeze training before obtaining any native outputs.
    expected = oracle([program for _, program, _ in suite], args.java)
    report = {"inputs": INPUTS, "training_branch_programs": 0, "results": []}
    for i, (title, programs, wiring) in enumerate(suite):
        for lang, source in programs.items():
            native = expected[lang][i*len(INPUTS):(i+1)*len(INPUTS)]
            region = compile_region(source, lang, model, rule=rule)
            assert [(j["variable"], j["on_true"] == j["incoming"], j["on_false"] == j["incoming"])
                    for j in region.joins] == wiring, (title, lang, region.joins)
            matched = [region.function(n) for n in INPUTS]
            assert matched == native, (title, lang, matched, native)
            errors = {}
            for intervention in ("true", "false", "invert"):
                changed = compile_region(source, lang, model, rule=rule, selection=intervention)
                errors[intervention] = sum(changed.function(n) != y for n,y in zip(INPUTS,native))
            report["results"].append(dict(program=title, language=lang, source=source, state=region.state,
                                          joins=region.joins, outputs=matched, intervention_errors=errors))
    report["native_matches"] = len(suite)*2*len(INPUTS)
    report["intervention_errors"] = {k: sum(row["intervention_errors"][k] for row in report["results"])
                                     for k in ("true","false","invert")}
    assert all(report["intervention_errors"].values())
    (ROOT/"outputs/conditional-joins.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report["native_matches"], report["intervention_errors"])


if __name__ == "__main__":
    main()
