import SequenceOptim.Training.InfoNCEAlignmentUniformity.AlignmentUniformityAndJensen
import SequenceOptim.Training.InfoNCEAlignmentUniformity.SimplexETFOptimality
import SequenceOptim.Training.InfoNCEAlignmentUniformity.CollapseAndWelchFloor

/-!
# Contrastive InfoNCE Alignment–Uniformity Geometry, Simplex-ETF Global Minimizer `iff` & Welch Oversubscription Floor

Barrel re-exporting:
- `AlignmentUniformityAndJensen` (alignment–uniformity decomposition, KL/tropical bridges, strict Jensen & paired Gram bound)
- `SimplexETFOptimality` (universal lower bound, asymmetric & symmetric CLIP Simplex-ETF `iff`, attainment)
- `CollapseAndWelchFloor` (collapse penalty, `K > d + 1` ETF obstruction, Welch coherence floor)
-/
