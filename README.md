# Neural Compiler Prototype
```
This is my weekend project which I've finally got some time to pursue. It's a Polyglot Neural IR Compiler: an end-to-end neural compiler that maps source code from multiple languages into one shared, continuous, executable representation. Continual learning is how I want to extend that representation as new languages arrive.
```

**[UNDER CONSTRUCTION]** A first narrow slice of the Python/Java shared Neural IR project. [Try the live loop explorer](https://mehshlok.github.io/neural-ir-compiler/).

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

The structured endpoint adapter estimates offsets from indexing patterns in CPython and OpenJDK sources. Its signed-offset runtime check compares Python, Java, and the IR interpreter. See [experiment setup](outputs/ENDPOINT_EXPERIMENT.md) for the pinned external alignment dependency. Install PyTorch, NumPy, SciPy, scikit-learn, threadpoolctl and tqdm in the Python environment. Follow the experiment setup before running modules that import unpaired-rosetta.

    python -m neural_ir.check_grounded_execution

## Attribution

The original project material is distributed under the [Apache License 2.0](LICENSE). Project attribution is in [NOTICE](NOTICE). If you use Neural IR in research, please cite the revision you used with [CITATION.cff](CITATION.cff). External dependencies, CPython and OpenJDK sources, and the upstream vec2vec and unpaired-rosetta projects retain their own licenses. Extracted source evidence can be regenerated locally using neural_ir.index_evidence and neural_ir.allocation_evidence.

## Browser demo

The [live geometric demo](https://mehshlok.github.io/neural-ir-compiler/) runs the exported neural weights locally in the browser. Choose **Try an off-by-one edit**, then move the Java vector by +1 step. The output changes while the source stays fixed. Open docs/index.html for offline use.

The browser model is separate from the earlier paired recurrent baseline. A parser extracts three endpoint spellings and two numeric literals. A character MLP (35 inputs, 16 tanh units, 4 latent coordinates) learns from unpaired source-index counts. Two fitted orthonormal directions carry the start and written endpoint shift. The executor receives only the latent vector and the runtime input. It projects, rounds, and executes a fixed ascending print loop. The manifold plot projects real model encodings. Its planar structure and coordinate meanings are architectural priors. Only three spellings are supported.

Train from the bundled source-derived counts with Python and PyTorch, then run the native differential check with Node and a JDK supporting Java source-file mode (optionally pass --jdk-bin).

    python -m neural_ir.geometric_model
    python -m neural_ir.check_geometric_execution

The trainer can rebuild the counts with --rebuild-counts after running the two source miners. It exports docs/weights.js and outputs/geometric-fit.json. The fit uses a form-balanced lower-decile loss on negated observed index shifts, with penalties for start drift and distance from the plane. The release checks three seeds, omission of each inclusive Java evidence file, native execution, a vector displacement, and removal of the learned spelling signal.

## Continual-learning experiments

Run the controlled operator benchmark with Python, NumPy, Node.js, and a Java runtime supporting source-file mode. Run the loop retention comparison with PyTorch as well. Both commands accept an optional --java path.

    python -m neural_ir.continual_methods
    python -m neural_ir.projected_endpoints

The first benchmark learns a masked operator from generated helper definitions in Python, Java, JavaScript and SQLite. It scores previously seen helper names on seven native execution inputs. All neural arms use the same frozen nonlinear features and update a linear readout. Replay keeps a reservoir of name/operator pairs. Projection stores a basis of old feature directions and fits the new batch in their orthogonal complement. Merging sums independently fitted readout updates, and the editing baseline applies one rank-one update per definition. The lookup control stores each observed binding. Results at each language stage are in [the four-language measurements](outputs/continual-methods.json).

The second experiment uses the original unpaired index observations. It compares updating only the final neural layer with projecting those same updates to preserve its previous outputs for the two Java spellings. See [the native endpoint measurements](outputs/projected-endpoints.json).

## Held-out program composition

[Explore eight reductions](https://mehshlok.github.io/neural-ir-compiler/composition.html) and inspect the integer operands, carried value and yield for each loop. The Python frontend uses the standard AST and the Java frontend uses javalang. Both lower a restricted one-accumulator snippet into the same integer block representation, inspired by [MLIR structured control flow](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scffor-scfforop). This implementation runs its own IR.

    python -m pip install numpy javalang==0.13.0
    python -m neural_ir.check_composition

Use a CPython installation with Lib/test/decimaltestdata and a JDK with source-file mode on PATH, or pass --java followed by the executable path. This command refits the arithmetic models, generates the plans, and compares printed outputs against both native runtimes. It reuses the released endpoint model. The replay-free source-only arm fits the spelling readout to three CPython operator functions using explicit primitive names. The separately supervised arm uses small, exact integer equations from decTest to infer coefficients over a supplied bilinear basis and factorizes the coefficient matrix to obtain latent coordinates. Neither arithmetic fit includes loop programs. Both frontends share the source spellings for integer addition, subtraction and multiplication. The evaluated subset requires safe signed 32-bit arithmetic, one counted loop, one carried integer and one final print.

## Inferring loop state

Run the structural experiment with the same dependencies as the composition check.

    python -m neural_ir.check_structural_region

The experiment fits a local backwards dependency rule from generated straight-line assignments using symbolic substitution as the teacher. It applies the fitted rule repeatedly across a counted loop to infer which variables to carry. A deterministic dataflow analysis provides a matched baseline. A one-slot intervention tests whether the extra state affects outputs. The compiler emits a function for the Python runtime and applies Java int wrapping for Java arithmetic. It evaluates zero through three carried values, zero iterations, overwrites, and an overflow case against native Python and Java. The grammar, iteration boundary, fixed-point algorithm and language-specific number semantics are supplied. [Measurements](outputs/structural-region.json)

### Conditional updates

Run the held-out branch experiment with the same Python and Java setup.

    python -m neural_ir.check_conditional_joins

Both frontends support integer comparisons and nested assignments inside the counted loop. Each arm starts with the incoming variable definitions. When the arms produce different definitions for a name, the compiler records the two incoming edges of a join and emits a move on each path. An omitted else reuses the incoming definition. The fitted straight-line dependency rule is reused inside the arms; the compiler supplies comparison semantics, branch traversal and merging. The evaluator checks the join wiring, native outputs and always-true, always-false and inverted-guard controls. [Conditional experiment results](outputs/conditional-joins.json)

### Learning the incoming edges

    python -m neural_ir.check_learned_joins

A pairwise logistic ranker fits two features (identifier equality and relative write position) from statically labeled synthetic straight-line assignments. At each join it chooses the incoming definition separately on each supplied predecessor path. Predicted edges feed code generation directly. Scope, candidate histories, join locations and the branch condition are supplied by the compiler. The benchmark compares the selector to exact reaching definitions and native execution across seven program shapes, their renamed variants and both languages. It includes equal-value overwrites where output equality can hide a wrong edge. [Measurements and control errors](outputs/learned-joins.json)

### Learning whether a join is needed

    python -m neural_ir.check_join_placement

A two-feature logistic gate is fitted on 400 synthetic straight-line prefix/continuation examples per seed. Training labels come from tracking one perturbed source binding through a shared continuation. At evaluation the compiler supplies a loop-body control-flow graph, compares predecessor definition identities, and propagates downstream uses backwards with the fitted dependency rule. The gate scores variable/boundary pairs inside the loop body; the existing selector supplies operands for emitted joins. The loop header and its carried state remain separately inferred. Hand-audited placement, native outputs, and no-join, differing-definitions-only and exact symbolic controls are reported in [placement measurements](outputs/join-placement.json).

### Predicting executable paths from source

    python -m neural_ir.check_source_paths

The standalone path experiment takes generated Python or Java snippets with assignments, nested if/else, one counted while loop and a final print. A lexer supplies statement categories and indentation/brace depth. A decision tree ranks candidate statement destinations from positions, relative depths and lexical markers between the statements. Each prediction becomes a program-counter update. Branch outcomes and statement arithmetic are supplied. The model receives no parsed successor edges at inference.

Training uses 80 Python program shapes. The static-teacher arm gets successor labels from the synthetic program generator; the source-only control predicts the next executable line in textual order. Evaluation uses 24 unseen shapes rendered in both languages and five integer inputs. Instrumented CPython and JVM runs supply reference traces, including guard outcomes. Graph structure and formatting are normalized, so the two language renderings are paired checks. See [scores and failed edge examples](outputs/source-paths.json). Install scikit-learn and NumPy and use a Java runtime with source-file mode (or pass --java).
