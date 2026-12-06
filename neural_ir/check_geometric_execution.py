"""Compare the shipped JS executor to native programs and intervene on its latent."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jdk-bin", type=Path)
    args = parser.parse_args()
    cases = []
    native = {"Python": [], "Java": []}
    for start in (-6, 1, 7):
        for shift in (-5, 0, 3, 8):
            for n in (-4, 0, 10, 17):
                sign = f"+ {shift}" if shift >= 0 else f"- {-shift}"
                py = f"for k in range({start}, n {sign}):\n    print(k)"
                cases.append(["Python", py, n])
                native["Python"].extend([f"n={n}", py, "print('|')"])
                for spelling in ("<", "<="):
                    ja = f"for (int k = {start}; k {spelling} n {sign}; k++) {{ System.out.println(k); }}"
                    cases.append(["Java", ja, n])
                    native["Java"].append('{int n=' + str(n) + ';' + ja + 'System.out.println("|");}')
    js = """
const {runLoop, encode, execute} = require('./docs/engine.js');
const weights = require('./docs/weights.js');
const assert = require('node:assert/strict');
const cases = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const output = {Python: [], Java: []};
for (const [lang, code, n] of cases) output[lang].push(...runLoop(lang, code, n).output, '|');
const z = encode('<=', 1, 0);
const strict = encode('<', 1, 0);
assert.equal(execute(z, 10).output.at(-1), 10);
assert.equal(execute(strict, 10).output.at(-1), 9);
const displaced = z.map((v,i) => v - weights.directions[i][1]);
assert.deepEqual(execute(displaced,10).output, execute(strict,10).output);
weights.layers.at(-1).weight.forEach(row => row.fill(0));
weights.layers.at(-1).bias.fill(0);
assert.deepEqual(encode('<',1,0), encode('<=',1,0));
assert.equal(execute(encode('<=',1,0),10).output.at(-1),9);
console.log(JSON.stringify(output));
"""
    predicted = json.loads(subprocess.check_output(["node", "-e", js], cwd=ROOT,
                           input=json.dumps(cases), text=True))
    scratch = ROOT / "work"
    scratch.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=scratch, suffix=".java", delete_on_close=False) as temp:
        temp.close()
        source = Path(temp.name)
        source.write_text("class Compare { public static void main(String[] args){\n"
                                              + "\n".join(native["Java"]) + "\n}}")
        java = str(args.jdk_bin / "java") if args.jdk_bin else "java"
        actual = {"Java": subprocess.check_output([java, str(source)], cwd=scratch, text=True),
                  "Python": subprocess.check_output([sys.executable, "-"], input="\n".join(native["Python"]), text=True)}
    for language, trace in actual.items():
        assert trace.splitlines() == list(map(str, predicted[language])), language
    print(f"{len(cases)} native outputs matched; vector displacement and network ablation passed.")

if __name__ == "__main__":
    main()
