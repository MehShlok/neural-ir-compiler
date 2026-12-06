# Endpoint retrieval experiment (2026-12-06)

Run both commands from the project root in the existing Python environment.

    python -m neural_ir.check_endpoint_labels
    python -m neural_ir.endpoint_experiment

The second command regenerates outputs/endpoint-results.json. The score for a case is the number of correct choices across two Python queries. Count a reversal only when both choices are correct. A positive margin means the intended Java candidate scored higher. Each JSON case contains both source queries, both Java candidates in exclusive/inclusive order, and both signed margins.

To recreate the environment, use CPython 3.13.2, the OpenJDK 24 source archive at the path in the script, PyTorch, SciPy, scikit-learn, NumPy and tqdm. Clone https://github.com/dominik-schnaus/unpaired-rosetta into work/geowarp and check out fdfad84ea488f29702a61a455be71622c4ff5d49. That repository supplies both aligners. Its vec2vec implementation is a benchmark port with architecture and training differences documented in its module, not the authors' original training script.

The two corpora are unpaired and drawn from different standard libraries. All runs reuse the same samples and frozen SVD encoders. Each sample is a single source header, so body semantics, nesting and multiline headers are outside this pilot. Probe labels and runtime outputs are used only for evaluation. Exact probe exclusion still permits similar templates in the training corpora. The number of seeds measures aligner variability on these clouds; the cases reuse one endpoint contrast.

Vec2vec uses its benchmark port's cosine readout in Java coordinates. This CPU run uses 600 steps of the implementation's 2,000-step warm-up. GeoWarP uses the same Java reference and its own centering. Scores compare retrieval decisions across methods; raw margins have different calibrations.
The optional command python -m neural_ir.endpoint_diagnostic measures within-language edit direction on the same frozen features. It uses labels in a separate diagnostic after the primary protocol was fixed. To use the scripts archive, extract its three Python files into neural_ir/.
The expanded scripts archive includes the follow-up drivers. From the project root, python -m neural_ir.endpoint_pooled runs the pooled lexical control. python -m neural_ir.endpoint_masked_encoder trains the source-only masked-token control. Both write signed margins under outputs/. Run python -m neural_ir.checkpoint_summary to refresh the compact table from recorded follow-up checkpoints.
