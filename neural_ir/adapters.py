from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ir import NIRProgram, counted_print_loop


class UnsupportedSourceError(ValueError):
    """Raised when source falls outside the deliberately small first subset."""


def _integer_constant(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    return None


def _tokens(text: str) -> tuple[str, ...]:
    lexemes = re.findall(r"-?\d+|[A-Za-z_$][\w$]*|<=|\+\+|==|!=|[-+*/%<>]=?|[^\s]", text)
    tokens: list[str] = []
    for lexeme in lexemes:
        if re.fullmatch(r"-?\d+", lexeme):
            digits = lexeme[1:] if lexeme.startswith("-") else lexeme
            tokens.extend(("<NUMBER>", "<NEGATIVE>" if lexeme.startswith("-") else "<NONNEGATIVE>"))
            tokens.extend(f"<DIGIT_{digit}>" for digit in digits)
            tokens.append("</NUMBER>")
        else:
            tokens.append(lexeme)
    return tuple(tokens)


def _fragment(role: str, text: str) -> tuple[str, ...]:
    return (role,) + _tokens(text)


class NeuralFeatureAdapter(nn.Module):
    """Encode actual source tokens, then project each fragment to shared space."""

    def __init__(self, vocabulary: Sequence[str], input_dim: int, shared_dim: int) -> None:
        super().__init__()
        self.bucket_count = 2048
        self.embedding = nn.Embedding(self.bucket_count, input_dim)
        self.fragment_encoder = nn.GRU(input_dim, input_dim, batch_first=True)
        self.projection = nn.Sequential(
            nn.Linear(input_dim, shared_dim),
            nn.GELU(),
            nn.Linear(shared_dim, shared_dim),
        )

    @property
    def shared_dim(self) -> int:
        return self.projection[-1].out_features

    def forward(self, features: Sequence[Sequence[str]]) -> Tensor:
        lengths = [max(1, len(feature)) for feature in features]
        width = max(lengths)
        ids = torch.zeros((len(features), width), dtype=torch.long)
        for row, feature in enumerate(features):
            for column, token in enumerate(feature):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
                ids[row, column] = int.from_bytes(digest, "little") % self.bucket_count
        device = self.embedding.weight.device
        embedded = self.embedding(ids.to(device))
        packed, _ = self.fragment_encoder(embedded)
        encoded = torch.stack([packed[i, length - 1] for i, length in enumerate(lengths)])
        return F.normalize(self.projection(encoded), p=2, dim=-1)


@dataclass
class AdaptedProgram:
    language: str
    program: NIRProgram
    local_features: dict[str, tuple[str, ...]]
    vectors: dict[str, Tensor]


class _SourceAdapter(nn.Module):
    language = ""
    vocabulary: tuple[str, ...] = ()

    def __init__(self, input_dim: int, shared_dim: int) -> None:
        super().__init__()
        self.vector_adapter = NeuralFeatureAdapter(self.vocabulary, input_dim, shared_dim)

    def _attach_vectors(self, program: NIRProgram, features: dict[str, tuple[str, ...]]) -> AdaptedProgram:
        ordered_ids = [node.id for node in program.nodes]
        vectors = self.vector_adapter([features[node_id] for node_id in ordered_ids])
        node_vectors = {
            node_id: vectors[index] for index, node_id in enumerate(ordered_ids)
        }
        program = NIRProgram(
            nodes=program.nodes,
            entry=program.entry,
            node_vectors=node_vectors,
        )
        return AdaptedProgram(
            language=self.language,
            program=program,
            local_features=features,
            vectors=node_vectors,
        )


class PythonAdapter(_SourceAdapter):
    language = "Python"
    vocabulary = ()

    def __init__(self, input_dim: int = 12, shared_dim: int = 24) -> None:
        super().__init__(input_dim, shared_dim)

    def adapt(self, source: str) -> AdaptedProgram:
        try:
            module = ast.parse(source)
        except SyntaxError as error:
            raise UnsupportedSourceError(str(error)) from error
        if len(module.body) == 1 and isinstance(module.body[0], ast.For):
            loop = module.body[0]
            if loop.orelse or not isinstance(loop.target, ast.Name):
                raise UnsupportedSourceError("Only a simple for-loop without an else clause is supported")
            variable = loop.target.id
            if not (isinstance(loop.iter, ast.Call) and isinstance(loop.iter.func, ast.Name)
                    and loop.iter.func.id == "range"):
                raise UnsupportedSourceError("Expected range(start, stop[, 1])")
            if loop.iter.keywords or len(loop.iter.args) not in (2, 3):
                raise UnsupportedSourceError("Expected range(start, stop[, 1]) with integer constants")
            values = [_integer_constant(arg) for arg in loop.iter.args]
            if any(value is None for value in values):
                raise UnsupportedSourceError("The range arguments must be integer constants")
            start, stop = values[:2]
            step = values[2] if len(values) == 3 else 1
            if step != 1:
                raise UnsupportedSourceError("The adapter supports a step of +1")
            if len(loop.body) != 1 or not isinstance(loop.body[0], ast.Expr):
                raise UnsupportedSourceError("Expected exactly one print(i) statement in the loop body")
            emit_node = loop.body[0]
            call = emit_node.value
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "print" and not call.keywords and len(call.args) == 1
                    and isinstance(call.args[0], ast.Name) and call.args[0].id == variable):
                raise UnsupportedSourceError("Expected print of the loop variable")
            header = ast.get_source_segment(source, loop) or "for"
            fragments = [ast.get_source_segment(source, arg) or ast.unparse(arg) for arg in loop.iter.args]
            init_text, condition_text = fragments[:2]
            update_text = fragments[2] if len(fragments) == 3 else "implicit +1"
            body_text = ast.get_source_segment(source, emit_node) or "print"
            features = {
                "initialize": _fragment("INIT", init_text),
                "condition": _fragment("TEST", condition_text),
                "emit": _fragment("EMIT", body_text),
                "increment": _fragment("UPDATE", update_text),
                "halt": _fragment("HALT", condition_text),
            }
            return self._attach_vectors(counted_print_loop(start, stop, variable), features)

        if (len(module.body) == 2 and isinstance(module.body[0], ast.Assign)
                and isinstance(module.body[1], ast.While)):
            assignment, loop = module.body
            if (len(assignment.targets) != 1 or not isinstance(assignment.targets[0], ast.Name)
                    or loop.orelse):
                raise UnsupportedSourceError("Expected one initialization and a while-loop without else")
            variable = assignment.targets[0].id
            start = _integer_constant(assignment.value)
            if start is None:
                raise UnsupportedSourceError("The initial value must be an integer constant")
            if not (isinstance(loop.test, ast.Compare) and isinstance(loop.test.left, ast.Name)
                    and loop.test.left.id == variable and len(loop.test.ops) == 1
                    and isinstance(loop.test.ops[0], ast.Lt) and len(loop.test.comparators) == 1):
                raise UnsupportedSourceError("Expected while variable < integer_constant")
            stop = _integer_constant(loop.test.comparators[0])
            if stop is None or len(loop.body) != 2:
                raise UnsupportedSourceError("Expected a constant while bound, print, and +1 update")
            emit_node, update_node = loop.body
            if not (isinstance(emit_node, ast.Expr) and isinstance(emit_node.value, ast.Call)
                    and isinstance(emit_node.value.func, ast.Name) and emit_node.value.func.id == "print"
                    and len(emit_node.value.args) == 1 and isinstance(emit_node.value.args[0], ast.Name)
                    and emit_node.value.args[0].id == variable):
                raise UnsupportedSourceError("Expected print of the loop variable")
            if not (isinstance(update_node, ast.AugAssign) and isinstance(update_node.target, ast.Name)
                    and update_node.target.id == variable and isinstance(update_node.op, ast.Add)
                    and _integer_constant(update_node.value) == 1):
                raise UnsupportedSourceError("Expected loop-variable += 1")
            get = lambda node: ast.get_source_segment(source, node) or ast.unparse(node)
            condition_text = get(loop.test)
            features = {
                "initialize": _fragment("INIT", get(assignment)),
                "condition": _fragment("TEST", condition_text),
                "emit": _fragment("EMIT", get(emit_node)),
                "increment": _fragment("UPDATE", get(update_node)),
                "halt": _fragment("HALT", condition_text),
            }
            return self._attach_vectors(counted_print_loop(start, stop, variable), features)
        raise UnsupportedSourceError("Expected a supported top-level for-loop or counted while-loop")


class JavaAdapter(_SourceAdapter):
    language = "Java"
    vocabulary = ()

    _main_wrapper = re.compile(
        r"\s*(?:public\s+)?class\s+[A-Za-z_$][\w$]*\s*\{\s*"
        r"public\s+static\s+void\s+main\s*\(\s*String\s*\[\s*\]\s*[A-Za-z_$][\w$]*\s*\)\s*\{\s*"
        r"(?P<body>.*?)\s*\}\s*\}\s*",
        re.DOTALL,
    )
    _loop = re.compile(
        r"for\s*\(\s*int\s+(?P<variable>[A-Za-z_$][\w$]*)\s*=\s*(?P<start>-?\d+)\s*;\s*"
        r"(?P<condition_variable>[A-Za-z_$][\w$]*)\s*<=\s*(?P<last>-?\d+)\s*;\s*"
        r"(?P<update_variable>[A-Za-z_$][\w$]*)\s*\+\+\s*\)\s*(?P<body>.+)",
        re.DOTALL,
    )
    _while_loop = re.compile(
        r"int\s+(?P<variable>[A-Za-z_$][\w$]*)\s*=\s*(?P<start>-?\d+)\s*;\s*"
        r"while\s*\(\s*(?P<condition_variable>[A-Za-z_$][\w$]*)\s*<\s*(?P<stop>-?\d+)\s*\)\s*\{\s*"
        r"System\s*\.\s*out\s*\.\s*println\s*\(\s*(?P<print_variable>[A-Za-z_$][\w$]*)\s*\)\s*;\s*"
        r"(?P<update_variable>[A-Za-z_$][\w$]*)\s*\+\+\s*;\s*\}",
        re.DOTALL,
    )
    _body = re.compile(
        r"\s*(?:\{\s*)?System\s*\.\s*out\s*\.\s*println\s*\(\s*"
        r"(?P<variable>[A-Za-z_$][\w$]*)\s*\)\s*;\s*(?:\}\s*)?",
        re.DOTALL,
    )

    def __init__(self, input_dim: int = 20, shared_dim: int = 24) -> None:
        super().__init__(input_dim, shared_dim)

    def adapt(self, source: str) -> AdaptedProgram:
        wrapper = self._main_wrapper.fullmatch(source)
        loop_source = wrapper.group("body") if wrapper else source
        while_match = self._while_loop.fullmatch(loop_source.strip())
        if while_match:
            groups = while_match.groupdict()
            variable = groups["variable"]
            if any(groups[key] != variable for key in ("condition_variable", "print_variable", "update_variable")):
                raise UnsupportedSourceError("The while-loop must read and update its initialized variable")
            start, stop = int(groups["start"]), int(groups["stop"])
            if not (-2**31 <= start <= 2**31 - 1 and -2**31 <= stop <= 2**31 - 1):
                raise UnsupportedSourceError("This initial subset excludes Java int overflow boundaries")
            features = {
                "initialize": _fragment("INIT", f"int {variable} = {start}"),
                "condition": _fragment("TEST", f"{variable} < {stop}"),
                "emit": _fragment("EMIT", f"System.out.println({variable})"),
                "increment": _fragment("UPDATE", f"{variable}++"),
                "halt": _fragment("HALT", f"{variable} < {stop}"),
            }
            return self._attach_vectors(counted_print_loop(start, stop, variable), features)
        loop_match = self._loop.fullmatch(loop_source.strip())
        if not loop_match:
            raise UnsupportedSourceError(
                "Expected one int for-loop with i <= constant, i++, and System.out.println(i)"
            )
        groups = loop_match.groupdict()
        variable = groups["variable"]
        if groups["condition_variable"] != variable or groups["update_variable"] != variable:
            raise UnsupportedSourceError(
                "The initializer, condition, update, and print must use the same variable"
            )
        body_match = self._body.fullmatch(groups["body"])
        if not body_match or body_match.group("variable") != variable:
            raise UnsupportedSourceError(
                "Expected exactly one System.out.println of the loop variable"
            )
        start, last = int(groups["start"]), int(groups["last"])
        # Keep Java int increment behavior equivalent to the unbounded NIR counter.
        if not (-2**31 <= start <= 2**31 - 1 and -2**31 <= last < 2**31 - 1):
            raise UnsupportedSourceError("This initial subset excludes Java int overflow boundaries")
        header_match = re.search(r"for\s*\((.*?)\)", loop_source, re.DOTALL)
        header = header_match.group(1) if header_match else ""
        body = groups["body"].strip().strip("{} ").strip()
        header_parts = [part.strip() for part in header.split(";")]
        init_tokens, condition_tokens, update_tokens = (_tokens(part) for part in header_parts)
        body_tokens = _tokens(body)
        features = {
            "initialize": ("INIT",) + init_tokens,
            "condition": ("TEST",) + condition_tokens,
            "emit": ("EMIT",) + body_tokens,
            "increment": ("UPDATE",) + update_tokens,
            "halt": ("HALT",) + condition_tokens,
        }
        return self._attach_vectors(counted_print_loop(start, last + 1, variable), features)


def alignment_loss(
    left: AdaptedProgram,
    right: AdaptedProgram,
    geometry_weight: float = 0.25,
    negative_left: AdaptedProgram | None = None,
    negative_right: AdaptedProgram | None = None,
    semantic_margin: float = 0.2,
) -> Tensor:
    """Match equivalent NIR roles, separate mismatched roles, and retain geometry.

    Use only with behaviorally equivalent programs whose NIR node roles match.
    A real training run needs many diverse pairs; one example is not sufficient.
    """
    if set(left.vectors) != set(right.vectors):
        raise ValueError("Programs do not have matching NIR node roles")
    right_nodes = right.program.by_id
    for node in left.program.nodes:
        paired = right_nodes[node.id]
        if node.op != paired.op or dict(node.edges) != dict(paired.edges):
            raise ValueError("The paired programs do not share the same NIR structure")
    roles = [node.id for node in left.program.nodes]
    x = torch.stack([left.vectors[role] for role in roles])
    y = torch.stack([right.vectors[role] for role in roles])
    if x.shape != y.shape:
        raise ValueError("Adapters must project into the same shared dimension")
    # A pointwise cosine objective admits the degenerate solution where every
    # node maps to one vector. Cross-role negatives make each role identifiable.
    logits = (x @ y.transpose(0, 1)) / 0.1
    labels = torch.arange(len(roles), device=logits.device)
    role_alignment = 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels)
    )
    x_geometry = x @ x.transpose(0, 1)
    y_geometry = y @ y.transpose(0, 1)
    geometry_preservation = F.mse_loss(x_geometry, y_geometry)
    total = role_alignment + geometry_weight * geometry_preservation
    if (negative_left is None) != (negative_right is None):
        raise ValueError("Provide negative examples for both languages or neither")
    if negative_left is not None and negative_right is not None:
        semantic_terms = []
        # Bound changes alter initialization and/or the loop test. Train those
        # vectors to separate genuinely different behaviors, not just align pairs.
        for role, argument in (("initialize", "value"), ("condition", "limit")):
            if left.program.by_id[role].args[argument] == negative_left.program.by_id[role].args[argument]:
                continue
            pos_left = F.cosine_similarity(left.vectors[role], right.vectors[role], dim=0)
            neg_left = F.cosine_similarity(left.vectors[role], negative_right.vectors[role], dim=0)
            pos_right = F.cosine_similarity(right.vectors[role], left.vectors[role], dim=0)
            neg_right = F.cosine_similarity(right.vectors[role], negative_left.vectors[role], dim=0)
            semantic_terms.extend((
                F.relu(semantic_margin + neg_left - pos_left),
                F.relu(semantic_margin + neg_right - pos_right),
            ))
        if semantic_terms:
            total = total + torch.stack(semantic_terms).mean()
    return total
