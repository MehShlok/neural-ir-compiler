"""Infer loop-carried values by dependency closure and emit a backend function."""
from dataclasses import dataclass
from .composition import Branch, java_region, python_region, require
from .composition_model import endpoint_delta
from .dependency_induction import transfer


def refs(expr):
    if isinstance(expr, str):
        return {expr}
    if isinstance(expr, int):
        return set()
    return refs(expr[1]) | refs(expr[2])


def written_names(statements):
    keys = set()
    for stmt in statements:
        if isinstance(stmt, Branch):
            keys.update(written_names(stmt.yes))
            keys.update(written_names(stmt.no))
        else:
            keys.add(stmt[0])
    return keys


def live_before(statements, live, rule):
    before = set(live)
    for stmt in reversed(statements):
        if isinstance(stmt, Branch):
            if before & (written_names(stmt.yes) | written_names(stmt.no)):
                before = (refs(stmt.guard) | live_before(stmt.yes, before, rule)
                          | live_before(stmt.no, before, rule))
        else:
            key, expression = stmt
            if rule is not None:
                before = transfer(rule, key, refs(expression), before)
            elif key in before:
                before.remove(key)
                before.update(refs(expression))
    return before


def infer_state(initial, index, updates, output, rule=None):
    outer = {key for key, _ in initial}
    written = written_names(updates)
    live = refs(output)
    require(live <= outer | {"n"}, "Output must be defined for zero iterations")
    # Trace the required exit values backwards through one straight-line body.
    # Repeat until dependencies carried from the previous iteration stabilize.
    while True:
        before = live_before(updates, live, rule)
        require(before <= outer | {index, "n"}, "Read of an uninitialized value")
        expanded = live | (before & outer)
        if expanded == live:
            break
        live = expanded
    return tuple(sorted(live & written & outer))


def java_int(value):
    return ((value + (1 << 31)) % (1 << 32)) - (1 << 31)


@dataclass
class CompiledRegion:
    state: tuple
    code: str
    function: object
    joins: tuple


def compile_region(source, language, model, *, rule=None, drop=(), selection="guard", selector=None, placement=None):
    require(language in ("Python", "Java"))
    require(selection in ("guard", "true", "false", "invert"))
    parse = python_region if language == "Python" else java_region
    initial, index, start, stop, form, updates, output = parse(source)
    names = {key for key, _ in initial}
    written = written_names(updates)
    require(not ({index, "n", "print", "range"} & names))
    require(not ({index, "n", "print", "range"} & written))
    require(index not in ("n", "range", "print"))
    if language == "Java":
        require(not (refs(stop) & written), "Java bound must be loop-invariant")
    state = infer_state(initial, index, updates, output, rule)
    require(set(drop) <= set(state))
    state = tuple(k for k in state if k not in drop)
    # Allocate backend locals ourselves: no source identifiers enter generated text.
    env = {"n": "arg"}
    lines = ["def generated(arg):"]
    vectors = []
    def emit(expr):
        if type(expr) is int:
            if language == "Java":
                require(-(1 << 31) <= expr < 1 << 31)
            return str(expr)
        if isinstance(expr, str):
            require(expr in env, "Unbound operand")
            return env[expr]
        token, a, b = expr
        vectors.append(model.vector(token))
        op = len(vectors) - 1
        return f"cast(apply(v[{op}], {emit(a)}, {emit(b)}))"
    for j,(key,expr) in enumerate(initial):
        value = emit(expr)
        env[key] = f"init{j}"
        lines.append(f"    {env[key]} = {value}")
    lo,hi = emit(start),emit(stop)
    lines.extend([f"    low = {lo}",f"    high = {hi} + {endpoint_delta(form)}",
                  "    guard(low, high)", "    for counter in range(low, high):"])
    for slot,key in enumerate(state):
        local = f"carry{slot}"
        lines.insert(-1,f"    {local} = {env[key]}")
        env[key] = local
    outer = dict(env)
    env[index] = "counter"
    if placement is not None:
        require(rule is not None, "Placement requires the dependency transfer rule")
        placement.analyze(updates, env.keys(), state, rule)
    joins = []
    serial = 0
    def fresh():
        nonlocal serial
        serial += 1
        return f"body{serial}"

    def emit_statements(statements, indent, history):
        nonlocal env
        if not statements:
            lines.append(indent + "pass")
        for stmt in statements:
            if not isinstance(stmt, Branch):
                key, expr = stmt
                value = emit(expr)
                env[key] = fresh()
                history.append((key, env[key]))
                lines.append(f"{indent}{env[key]} = {value}")
                continue
            op, left, right = stmt.guard
            guard = f"({emit(left)} {op} {emit(right)})"
            if selection == "invert":
                guard = "not " + guard
            elif selection != "guard":
                guard = str(selection == "true")
            incoming = env.copy()
            lines.append(f"{indent}if {guard}:")
            true_path = history.copy()
            emit_statements(stmt.yes, indent + "    ", true_path)
            yes = env.copy()
            split = len(lines)
            env = incoming.copy()
            lines.append(indent + "else:")
            false_path = history.copy()
            emit_statements(stmt.no, indent + "    ", false_path)
            no = env.copy()
            env = {}
            true_moves = []
            touched = written_names(stmt.yes) | written_names(stmt.no)
            for key in sorted(yes.keys() & no.keys()):
                if placement is not None and not placement.needs(stmt, key):
                    # A pruned definition can be referenced by dead, pure arithmetic.
                    # Never read a branch-local temporary on the opposite path.
                    env[key] = incoming.get(key, "0") if yes[key] != no[key] else yes[key]
                    continue
                if placement is None and key not in touched:
                    env[key] = yes[key]
                    continue
                merged = fresh()
                # Candidate histories include other names and overwritten definitions.
                # The learned path never consults the reference reaching definitions.
                yes_edge = yes[key] if selector is None else selector(key, true_path)
                no_edge = no[key] if selector is None else selector(key, false_path)
                true_moves.append(f"{indent}    {merged} = {yes_edge}")
                lines.append(f"{indent}    {merged} = {no_edge}")
                joins.append(dict(variable=key, result=merged, on_true=yes_edge, on_false=no_edge,
                                  incoming=incoming.get(key)))
                history.append((key, merged))
                env[key] = merged
            lines[split:split] = true_moves

    emit_statements(updates, "        ", list(env.items()))
    lines.extend(f"        {outer[key]} = {env[key]}" for key in state)
    env = outer
    lines.append(f"    return {emit(output)}")
    code = "\n".join(lines)
    def guard(lo, hi):
        require(hi-lo <= 10000, "Iteration budget exceeded")
        if language == "Java":
            require(hi <= (1 << 31)-1, "Counter wrap-around outside finite loop subset")
    scope = {"__builtins__": {}, "range": range, "guard": guard, "apply": model.evaluate,
             "v": vectors, "cast": java_int if language=="Java" else int}
    exec(compile(code,"<structured-region>","exec"),scope)
    def run(n):
        require(type(n) is int)
        if language=="Java":
            require(-(1 << 31) <= n < 1 << 31)
        return scope["generated"](n)
    return CompiledRegion(state, code, run, tuple(joins))
