# Analogies and Corrections Log

## 2026-12-05

- **Clarified:** An IR is the structured program description (operations and how they connect); metadata is extra information attached to it. An IR may include information needed to preserve behavior, but it is not simply metadata and need not contain every fact a compiler knows.
- **Mistake caught:** The first alignment loss allowed every node vector to collapse to the same direction, producing a misleading near-zero score. We measured pairwise cosine similarity of 1.0 across all roles, then added mismatched-role negatives to the objective. The retrained vectors distinguish roles (mean off-diagonal cosine -0.232 on the checked example).
- **Evaluation correction:** We initially compared training loss with semantic-negative terms against validation loss without them. We also treated empty loops with different bounds as different behaviors. Metrics now use the same objective, and negative pairs are selected by printed output; the current held-out loss is 0.2408.

## 2026-12-06

- **Follow-up:** Compositional sign-and-digit encoding lowered held-out alignment loss from 0.2408 to 0.1482; runtime parity remained correct on all 4 held-out pairs.

