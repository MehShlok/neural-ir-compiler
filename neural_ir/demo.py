from pathlib import Path

from .adapters import JavaAdapter, PythonAdapter, alignment_loss
from .ir import NIRInterpreter
from .training import load_checkpoint


PYTHON_SOURCE = """for i in range(1, 11):
    print(i)
"""

JAVA_SOURCE = """public class Main {
    public static void main(String[] args) {
        for (int i = 1; i <= 10; i++) {
            System.out.println(i);
        }
    }
}
"""


def main() -> None:
    checkpoint = Path(__file__).parent / "checkpoints" / "counted-loop.pt"
    if checkpoint.exists():
        python_adapter, java_adapter = load_checkpoint(checkpoint)
        print(f"Loaded trained adapters from {checkpoint}")
    else:
        python_adapter, java_adapter = PythonAdapter(), JavaAdapter()
        print("No trained checkpoint found; using random adapter initialization.")
    python_program = python_adapter.adapt(PYTHON_SOURCE)
    java_program = java_adapter.adapt(JAVA_SOURCE)
    interpreter = NIRInterpreter()

    for adapted in (python_program, java_program):
        result = interpreter.execute(adapted.program)
        vector_size = next(iter(adapted.vectors.values())).numel()
        print(
            f"{adapted.language}: {len(adapted.program.nodes)} NIR nodes; "
            f"shared vector size {vector_size}"
        )
        print(result.stdout, end="")

    loss = alignment_loss(python_program, java_program).item()
    print(f"Initial cross-language alignment loss: {loss:.4f}")
    print("This checkpoint covers only the supported counted-loop patterns.")


if __name__ == "__main__":
    main()
