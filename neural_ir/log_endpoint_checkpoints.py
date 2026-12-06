"""Append each completed checkpoint once to the dated experiment log."""
import json
from pathlib import Path
from neural_ir.endpoint_orientation import analyze

def record():
    out = Path("outputs")
    log = out/"PROJECT_LOG.md"
    existing = log.read_text(encoding="utf8")
    lines = []
    for path in sorted(out.glob("endpoint-followup-*.json")):
        runs = json.loads(path.read_text())
        for row, diagnostic in zip(runs, analyze(path)):
            if row["method"] != "vec2vec":
                continue
            setting = path.stem.removeprefix("endpoint-followup-")
            key = f"vec2vec {setting} step {row['step']}:"
            if key not in existing:
                lines.append(f"- {key} {row['both']}/24 reversals, {row['correct']}/48 choices, {diagnostic['oriented']}/24 correct edit directions; mean training loss {row['mean_last_100_loss']:.3f}.")
    if lines:
        with log.open("a", encoding="utf8") as f:
            f.write("\n".join(lines)+"\n")
if __name__ == "__main__":
    record()
