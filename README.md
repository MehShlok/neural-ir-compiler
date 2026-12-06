# Neural Compiler Prototype

## [UNDER CONSTRUCTION]
A first narrow slice of the Python/Java shared Neural IR project. [Try the live loop explorer](https://mehshlok.github.io/neural-ir-compiler/).

## What is here

- A Python front end based on Python's built-in AST parser.
- A deliberately restricted Java front end for one counted int loop that prints its counter. It accepts the standard Main.main wrapper used in the example.
- A shared control-flow graph with explicit initialize, compare, print, increment, and halt operations; learned vectors are attached to its nodes.
- A small NIR interpreter that executes this graph.
- Separate learnable token embeddings and recurrent encoders for Python and Java syntax fragments. Both project to the configured shared dimension.
- Integer literals are represented by sign and ordered digit tokens so different numeric values can share learned digit features.
- A paired objective that matches equivalent NIR roles, separates mismatched roles, preserves pairwise geometry, and uses different-output loops as semantic negatives.

## Current boundary

The front ends recognize counted `for` loops and equivalent `while` loops with constant bounds, a step of +1, and printing the loop variable. This is an architecture prototype, not a general Python or Java compiler.

The source adapters read actual syntax tokens from the supported loop header and body, then encode those fragments into node vectors. They lower the supported syntax to a common graph deterministically. The interpreter uses the explicit operations and edges; the vectors do not define execution. A trained checkpoint currently covers one syntax family only, and the included alignment result is not evidence of general semantic transfer.

## Run the demonstration

From the project directory, run:

    python -m neural_ir.demo

## Train the initial alignment baseline

The script creates 25 training pairs and 4 held-out pairs by using the same loop bounds to generate both language versions. Pairs mix `for` and `while` syntax; held-out pairs also vary numeric bounds and include explicit Python steps and unbraced Java bodies. This is a small syntax-shift check within the same loop semantics, not broad language generalization. It saves a local checkpoint under neural_ir/checkpoints.

    python -m neural_ir.training --epochs 80

## Compare source behavior with NIR

This compiles and runs the Java source, runs the Python source, and compares both outputs with the NIR interpreter. If java and javac on PATH do not work, pass the JDK bin directory.

    python -m neural_ir.validation --jdk-bin "C:\Program Files\Java\jdk-24\bin"

## Source-grounded endpoint experiment

The structured endpoint adapter estimates offsets from indexing patterns in CPython and OpenJDK sources. Its signed-offset runtime check compares Python, Java, and the IR interpreter. See [the project log](outputs/PROJECT_LOG.md) for scope and results and [experiment setup](outputs/ENDPOINT_EXPERIMENT.md) for the pinned external alignment dependency. Install PyTorch, NumPy, SciPy, scikit-learn, threadpoolctl and tqdm in the Python environment. Follow the experiment setup before running modules that import unpaired-rosetta.

    python -m neural_ir.check_grounded_execution

## Attribution

The original project material is distributed under the [Apache License 2.0](LICENSE). Project attribution is in [NOTICE](NOTICE). If you use Neural IR in research, please cite the revision you used with [CITATION.cff](CITATION.cff). External dependencies, CPython and OpenJDK sources, and the upstream vec2vec and unpaired-rosetta projects retain their own licenses. Extracted source evidence can be regenerated locally using neural_ir.index_evidence and neural_ir.allocation_evidence.

## Browser demo

Open [the loop explorer](docs/index.html) in a browser to edit and compare two counted loops. GitHub Pages can serve the docs directory directly.
