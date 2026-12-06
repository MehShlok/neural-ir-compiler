"""Learn a placement gate, then apply it at every boundary of a loop-body CFG."""
from dataclasses import dataclass, field
import random

import numpy as np

from .composition import Branch
from .structural_region import refs
from .dependency_induction import transfer


def signals(versions, live):
    return [1., float(len(set(versions)) > 1), float(live)]


def fit_gate(seed=7, examples=400):
    """Static teacher: trace a queried symbolic output after one or two prefixes."""
    rng = random.Random(seed)
    x, y = [], []
    for _ in range(examples):
        # Origin tags identify definitions, including equal-valued assignments.
        initial = {k: (k, 0) for k in "xyz"}
        paths = []
        for arm in range(rng.choice((1, 2))):
            env = initial.copy()
            for i in range(rng.randrange(4)):
                env[rng.choice("xyz")] = (arm, i+1)
            paths.append(env)
        query, candidate = rng.choice("xyz"), rng.choice("xyz")
        suffix = [(rng.choice("xyz"), rng.choice("xyz")) for _ in range(rng.randrange(4))]
        def trace(bindings):
            env = bindings.copy()
            for dst, src in suffix:
                env[dst] = env[src]
            return env[query]
        live = trace(initial) == initial[candidate]
        # Perturb just the candidate's incoming binding and observe static provenance.
        observed = []
        for path in paths:
            bindings = initial.copy()
            bindings[candidate] = path[candidate]
            observed.append(trace(bindings))
        x.append(signals([p[candidate] for p in paths], live))
        y.append(float(len(set(observed)) > 1))
    x, y = np.array(x), np.array(y)
    w = np.zeros(3)
    for _ in range(20):
        p = 1/(1+np.exp(-x@w))
        grad = x.T@(p-y)/len(y) + 1e-4*w
        hess = (x.T*(p*(1-p)))@x/len(y) + 1e-4*np.eye(3)
        w -= np.linalg.solve(hess, grad)
    return w


@dataclass
class Boundary:
    parents: tuple
    update: object = None
    guard: set = field(default_factory=set)


class Placement:
    def __init__(self, weights):
        self.weights = weights
        self.decisions = []
        self.sites = {}

    def analyze(self, statements, entry, exit_live, rule):
        self.decisions.clear()
        self.sites.clear()
        nodes = [Boundary(())]
        def sequence(body, prev):
            for stmt in body:
                if isinstance(stmt, Branch):
                    branch = len(nodes)
                    nodes.append(Boundary((prev,), guard=refs(stmt.guard)))
                    left = sequence(stmt.yes, branch)
                    right = sequence(stmt.no, branch)
                    prev = len(nodes)
                    nodes.append(Boundary((left, right)))
                    self.sites[id(stmt)] = prev
                else:
                    nodes.append(Boundary((prev,), update=stmt))
                    prev = len(nodes)-1
            return prev
        end = sequence(statements, 0)
        live_after = [set() for _ in nodes]
        live_after[end].update(exit_live)
        live_in = []
        for i in range(len(nodes)-1,-1,-1):
            node = nodes[i]
            live = live_after[i] | node.guard
            if node.update is not None:
                name, expr = node.update
                live = transfer(rule, name, refs(expr), live)
            for parent in node.parents:
                live_after[parent].update(live)
            live_in.append(live)
        live_in.reverse()
        envs = [{name: ("entry", name) for name in entry}]
        self.kept = set()
        for i,node in enumerate(nodes[1:],1):
            incoming = [envs[j] for j in node.parents]
            env = {}
            for name in sorted(set.intersection(*(set(e) for e in incoming))):
                origins = [e[name] for e in incoming]
                features = signals(origins, name in live_in[i])
                keep = bool(self.weights @ features > 0)
                self.decisions.append((i,name,keep))
                if keep:
                    self.kept.add((i,name))
                env[name] = ("merge",i,name) if keep else origins[0]
            if node.update is not None:
                env[node.update[0]] = ("write",i)
            envs.append(env)

    def needs(self, stmt, key):
        return (self.sites[id(stmt)],key) in self.kept
