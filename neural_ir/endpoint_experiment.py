from pathlib import Path
import hashlib
import itertools
import json
import random
import re
import sys
import sysconfig
import zipfile
from unittest.mock import patch

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from torch.nn.functional import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work/geowarp"))
from unpaired_rosetta import WassersteinProcrustes
from unpaired_rosetta.baselines.vec2vec import Vec2Vec
from unpaired_rosetta.qap import MPOptQAPSolver


def tokens(text):
    return re.findall(r"[A-Za-z_$][\w$]*|\d+|<=|>=|\+\+|\S", text)


def corpus():
    lib = Path(sysconfig.get_path("stdlib"))
    py, java = set(), set()
    for path in sorted(lib.rglob("*.py")):
        if any(p in {"site-packages", "test", "tests"} for p in path.relative_to(lib).parts):
            continue
        for line in path.read_text(encoding="utf8", errors="replace").splitlines():
            if re.match(r"^\s*for\s+\w+\s+in\s+", line) and line.strip().endswith(":"):
                py.add(line.strip())
    with zipfile.ZipFile("C:/Program Files/Java/jdk-24/lib/src.zip") as archive:
        for path in sorted(archive.namelist()):
            if path.endswith(".java"):
                for line in archive.read(path).decode("utf8", "replace").splitlines():
                    if re.match(r"^\s*for\s*\(", line) and line.strip().endswith("{"):
                        java.add(line.strip())
    return sorted(py), sorted(java)


class Encoder:
    def __init__(self, docs):
        self.vectorizer = TfidfVectorizer(tokenizer=tokens, token_pattern=None,
                                          lowercase=False, ngram_range=(1, 2))
        matrix = self.vectorizer.fit_transform(docs)
        self.svd = TruncatedSVD(n_components=24, random_state=41).fit(matrix)

    def __call__(self, docs):
        matrix = self.vectorizer.transform(docs)
        return normalize(torch.from_numpy(self.svd.transform(matrix)).float())


def exact_assignment(self, cost_x, cost_y, linear, seed):
    perms = torch.tensor(list(itertools.permutations(range(len(cost_x)))))
    values = (cost_x * cost_y[perms[:, :, None], perms[:, None, :]]).sum((1, 2))
    if linear is not None:
        values += linear[torch.arange(len(cost_x)), perms].sum(1)
    return perms[values.argmin()]


def probes():
    for i, (var, bound, start) in enumerate(itertools.product(
            ["i", "index", "counter"], ["n", "size", "limit", "length"], [0, 1])):
        other = ["k", "idx", "pos"][i % 3]
        py = [f"for {var} in range({start}, {bound}{edit}):" for edit in ("", " + 1")]
        ja = [f"for (int {other} = {start}; {other} {op} {bound}; {other}++) {{" for op in ("<", "<=")]
        yield py, ja


def main():
    pairs = list(probes())
    sources = corpus()
    encoders, clouds, manifest = [], [], []
    for lang, docs in enumerate(sources):
        reserved = {tuple(tokens(s)) for pair in pairs for s in pair[lang]}
        docs = [d for d in docs if tuple(tokens(d)) not in reserved]
        sample = random.Random(101 + lang).sample(docs, min(1200, len(docs)))
        encoder = Encoder(sample)
        encoders.append(encoder)
        clouds.append(encoder(sample))
        manifest.append(dict(available=len(docs), sampled=len(sample),
                             sha256=hashlib.sha256("\n".join(sample).encode()).hexdigest()))
    results = []
    for seed in (3, 13, 23):
        for name, model in [
            ("GeoWarP", WassersteinProcrustes(num_clusters=6, num_restarts=6, batch_size=128, num_iterations=30)),
            ("vec2vec", Vec2Vec(batch_size=64, num_steps=600, hidden_dim=64, device="cpu")),
        ]:
            with patch.object(MPOptQAPSolver, "solve", exact_assignment):
                model.fit(*clouds, randomness=seed)
            cases = []
            for idx, (py, ja) in enumerate(pairs):
                order = [idx % 2, 1 - idx % 2]
                with torch.no_grad():
                    scores = model.similarity(encoders[0](py), encoders[1]([ja[k] for k in order]))
                margins = [float(scores[k, order.index(k)] - scores[k, order.index(1-k)]) for k in range(2)]
                cases.append(dict(python=py, java=ja, margins=margins))
            margins = np.array([x["margins"] for x in cases])
            assert np.isfinite(margins).all()
            row = dict(method=name, seed=seed, correct=int((margins>1e-7).sum()),
                       both=int((margins>1e-7).all(axis=1).sum()), ties=int((abs(margins)<=1e-7).sum()), cases=cases)
            results.append(row)
            print(name, seed, row["correct"], row["both"], row["ties"], flush=True)
            (ROOT/"outputs/endpoint-results.json").write_text(json.dumps(dict(corpus=manifest, runs=results), indent=2))

if __name__ == "__main__":
    main()
