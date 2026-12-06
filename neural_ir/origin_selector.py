"""A pairwise pointer fitted to masked definition links in synthetic straight-line source."""
import ast
import random

import numpy as np


class OriginSelector:
    def __init__(self, weights):
        self.weights = weights

    @staticmethod
    def features(name, path):
        length = len(path)
        return np.array([(key == name, (i + 1) / length) for i, (key, _) in enumerate(path)])

    def __call__(self, name, path):
        scores = self.features(name, path) @ self.weights
        return path[int(np.argmax(scores))][1]

    @classmethod
    def fit(cls, seed, examples=400):
        rng = random.Random(seed)
        pairs = []
        for _ in range(examples):
            names = ["violet", "amber", "ochre", "teal"]
            writes = [rng.choice(names) for _ in range(rng.randint(3, 12))]
            tags = rng.sample(range(100, 1000), len(writes))
            query = rng.choice(writes)
            # Unique source literals identify origins even after variables are overwritten.
            # Construct the answer statically. Only equality and position enter the ranker.
            environment = dict(zip(writes, tags))
            source = "\n".join(f"{k} = {v}" for k,v in zip(writes,tags))
            source += f"\nassert {query} == {environment[query]}"
            *assignments, assertion = ast.parse(source).body
            path = [(s.targets[0].id,s.value.value) for s in assignments]
            features = cls.features(assertion.test.left.id,path)
            answer = assertion.test.comparators[0].value
            correct = next(i for i, (_,tag) in enumerate(path) if tag == answer)
            pairs.extend(features[correct] - np.delete(features, correct, axis=0))
        differences = np.asarray(pairs)
        weights = np.zeros(2)
        # Pairwise logistic loss. Newton updates with a small L2 penalty.
        for _ in range(20):
            miss = 1 / (1 + np.exp(np.clip(differences @ weights, -60, 60)))
            regularizer = 1e-4
            grad = -(differences.T @ miss) / len(miss) + regularizer * weights
            hess = (differences.T * (miss*(1-miss))) @ differences / len(miss)
            weights -= np.linalg.solve(hess + regularizer*np.eye(2),grad)
        return cls(weights)
