from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor

from .adapters import AdaptedProgram, JavaAdapter, PythonAdapter, alignment_loss


@dataclass(frozen=True)
class EquivalentPair:
    example_id: str
    python_source: str
    java_source: str


def make_counted_loop_pairs() -> tuple[list[EquivalentPair], list[EquivalentPair]]:
    """Generate equivalent training and held-out loop examples by construction."""
    train: list[EquivalentPair] = []
    validation: list[EquivalentPair] = []
    variables = ("i", "count", "step")
    train_starts = (-4, -1, 0, 1, 3)
    train_lengths = (0, 1, 2, 5, 10)
    validation_cases = ((-10, 3), (5, 2), (12, 9), (-2, 17))

    def make_pair(
        index: int,
        start: int,
        length: int,
        syntax_shift: bool = False,
        python_while: bool = False,
        java_while: bool = False,
    ) -> EquivalentPair:
        stop = start + length
        last = stop - 1
        variable = variables[index % len(variables)]
        step_clause = ", 1" if syntax_shift else ""
        if python_while:
            python_source = (
                f"{variable} = {start}\n"
                f"while {variable} < {stop}:\n"
                f"    print({variable})\n"
                f"    {variable} += 1\n"
            )
        else:
            python_source = (
                f"for {variable} in range({start}, {stop}{step_clause}):\n"
                f"    print({variable})\n"
            )
        class_name = f"LoopCase{index}"
        if java_while:
            java_source = (
                f"class {class_name} {{\n"
                f"    public static void main(String[] args) {{\n"
                f"        int {variable} = {start};\n"
                f"        while ({variable} < {stop}) {{\n"
                f"            System.out.println({variable});\n"
                f"            {variable}++;\n"
                f"        }}\n"
                f"    }}\n"
                f"}}\n"
            )
        elif syntax_shift:
            java_source = (
                f"class {class_name} {{\n"
                f"    public static void main(String[] args) {{\n"
                f"        for (int {variable} = {start}; {variable} <= {last}; {variable}++)\n"
                f"            System.out.println({variable});\n"
                f"    }}\n"
                f"}}\n"
            )
        else:
            java_source = (
                f"public class {class_name} {{\n"
                f"    public static void main(String[] args) {{\n"
                f"        for (int {variable} = {start}; {variable} <= {last}; {variable}++) {{\n"
                f"            System.out.println({variable});\n"
                f"        }}\n"
                f"    }}\n"
                f"}}\n"
            )
        return EquivalentPair(f"loop-{index}", python_source, java_source)

    index = 0
    for start in train_starts:
        for length in train_lengths:
            train.append(
                make_pair(
                    index,
                    start,
                    length,
                    python_while=index % 2 == 0,
                    java_while=index % 3 != 0,
                )
            )
            index += 1
    for start, length in validation_cases:
        validation.append(
            make_pair(
                index,
                start,
                length,
                syntax_shift=True,
                python_while=index % 2 == 0,
                java_while=index % 2 == 1,
            )
        )
        index += 1
    return train, validation


def _loss_for_pair(
    pair: EquivalentPair,
    python_adapter: PythonAdapter,
    java_adapter: JavaAdapter,
    negative_pair: EquivalentPair | None = None,
) -> tuple[Tensor, AdaptedProgram, AdaptedProgram]:
    python_program = python_adapter.adapt(pair.python_source)
    java_program = java_adapter.adapt(pair.java_source)
    negative_python = negative_pair and python_adapter.adapt(negative_pair.python_source)
    negative_java = negative_pair and java_adapter.adapt(negative_pair.java_source)
    return alignment_loss(
        python_program,
        java_program,
        negative_left=negative_python,
        negative_right=negative_java,
    ), python_program, java_program


def _mean_loss(
    pairs: Sequence[EquivalentPair], python_adapter: PythonAdapter, java_adapter: JavaAdapter
) -> float:
    with torch.no_grad():
        losses = [
            _loss_for_pair(
                pair,
                python_adapter,
                java_adapter,
                _different_behavior_pair(pair, pairs, python_adapter),
            )[0]
            for pair in pairs
        ]
        return torch.stack(losses).mean().item()


def _behavior_key(source: str, adapter: PythonAdapter) -> tuple[int, ...]:
    program = adapter.adapt(source).program
    start = int(program.by_id["initialize"].args["value"])
    stop = int(program.by_id["condition"].args["limit"])
    return tuple(range(start, stop))


def _different_behavior_pair(
    pair: EquivalentPair,
    candidates: Sequence[EquivalentPair],
    python_adapter: PythonAdapter,
) -> EquivalentPair:
    key = _behavior_key(pair.python_source, python_adapter)
    for candidate in candidates:
        if candidate.example_id != pair.example_id and _behavior_key(candidate.python_source, python_adapter) != key:
            return candidate
    raise ValueError("A semantic contrastive batch needs at least two different behaviors")


def train_adapters(
    train_pairs: Sequence[EquivalentPair],
    validation_pairs: Sequence[EquivalentPair],
    *,
    epochs: int = 80,
    learning_rate: float = 0.01,
    seed: int = 17,
    python_input_dim: int = 12,
    java_input_dim: int = 20,
    shared_dim: int = 24,
) -> tuple[PythonAdapter, JavaAdapter, list[dict[str, float]]]:
    if not train_pairs:
        raise ValueError("At least one training pair is required")
    if not validation_pairs:
        raise ValueError("At least one held-out pair is required")
    if epochs < 1:
        raise ValueError("epochs must be positive")

    random.seed(seed)
    torch.manual_seed(seed)
    python_adapter = PythonAdapter(python_input_dim, shared_dim)
    java_adapter = JavaAdapter(java_input_dim, shared_dim)
    optimizer = torch.optim.Adam(
        list(python_adapter.parameters()) + list(java_adapter.parameters()),
        lr=learning_rate,
    )
    history: list[dict[str, float]] = []
    initial_train = _mean_loss(train_pairs, python_adapter, java_adapter)
    initial_validation = _mean_loss(validation_pairs, python_adapter, java_adapter)
    history.append(
        {"epoch": 0.0, "train_loss": initial_train, "validation_loss": initial_validation}
    )

    for epoch in range(1, epochs + 1):
        python_adapter.train()
        java_adapter.train()
        shuffled = list(train_pairs)
        random.shuffle(shuffled)
        epoch_loss = 0.0
        for pair in shuffled:
            negative = _different_behavior_pair(pair, train_pairs, python_adapter)
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = _loss_for_pair(pair, python_adapter, java_adapter, negative)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach().item()

        python_adapter.eval()
        java_adapter.eval()
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": epoch_loss / len(shuffled),
                "validation_loss": _mean_loss(validation_pairs, python_adapter, java_adapter),
            }
        )
    return python_adapter, java_adapter, history


def save_checkpoint(
    path: Path,
    python_adapter: PythonAdapter,
    java_adapter: JavaAdapter,
    history: Sequence[dict[str, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "python_input_dim": python_adapter.vector_adapter.embedding.embedding_dim,
            "java_input_dim": java_adapter.vector_adapter.embedding.embedding_dim,
            "shared_dim": python_adapter.vector_adapter.shared_dim,
            "python_state_dict": python_adapter.state_dict(),
            "java_state_dict": java_adapter.state_dict(),
            "history": list(history),
        },
        path,
    )


def load_checkpoint(path: Path) -> tuple[PythonAdapter, JavaAdapter]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported adapter checkpoint format")
    python_adapter = PythonAdapter(
        checkpoint["python_input_dim"], checkpoint["shared_dim"]
    )
    java_adapter = JavaAdapter(
        checkpoint["java_input_dim"], checkpoint["shared_dim"]
    )
    python_adapter.load_state_dict(checkpoint["python_state_dict"])
    java_adapter.load_state_dict(checkpoint["java_state_dict"])
    python_adapter.eval()
    java_adapter.eval()
    return python_adapter, java_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the first Python/Java NIR adapters.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "checkpoints" / "counted-loop.pt",
    )
    args = parser.parse_args()
    train_pairs, validation_pairs = make_counted_loop_pairs()
    python_adapter, java_adapter, history = train_adapters(
        train_pairs, validation_pairs, epochs=args.epochs
    )
    save_checkpoint(args.output, python_adapter, java_adapter, history)
    initial, final = history[0], history[-1]
    print(f"Pairs: {len(train_pairs)} train, {len(validation_pairs)} held out")
    print(
        f"Train alignment loss: {initial['train_loss']:.4f} -> "
        f"{final['train_loss']:.4f}"
    )
    print(
        f"Held-out alignment loss: {initial['validation_loss']:.4f} -> "
        f"{final['validation_loss']:.4f}"
    )
    print(f"Checkpoint: {args.output.resolve()}")
    print("Pairs include for/while loops; held-out pairs also shift values and loop syntax across languages.")


if __name__ == "__main__":
    main()
