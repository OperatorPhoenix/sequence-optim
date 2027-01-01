import SequenceOptim.Emergence.DeltaNetKaczmarzICL.PythagoreanDescent
import SequenceOptim.Emergence.DeltaNetKaczmarzICL.OrthonormalGramKKT
import SequenceOptim.Emergence.DeltaNetKaczmarzICL.MultiStepAndFarkas
import SequenceOptim.Emergence.DeltaNetKaczmarzICL.DeltaNetRecencyCrosstalkWhitening

/-!
# Kaczmarz–DeltaNet In-Context Learning: Exact Pythagorean Descent, Gram-KKT Equivalence & Farkas Conflict Obstruction

Thin barrel re-exporting all four submodules of `SequenceOptim.Emergence.DeltaNetKaczmarzICL`:
1. `PythagoreanDescent`: Frobenius geometry, `ControlFlipLaw.eraseWrite` row bridge, general/normalized
   Kaczmarz (`arXiv:2605.08587`) Pythagorean descent, `0 ≤ β ≤ 2` contraction window, steepest
   `β = 1`, and `β = 2` reflection isometry.
2. `OrthonormalGramKKT`: 1-pass orthonormal closed form, direct `ExactGramEditDichotomy` KKT
   certificate and Pythagorean surplus bridge, unique minimum-Frobenius-norm / minimal-perturbation
   interpolator.
3. `MultiStepAndFarkas`: finite-horizon energy telescope, online/cyclic `Tendsto ... (nhds 0)`,
   greedy lower-frame-bound geometric decay, and `FarkasReduced.farkas_rect` conflict obstruction
   with sharp positive residual error floor.
4. `DeltaNetRecencyCrosstalkWhitening`: exact 1-pass recency–crosstalk identity, coherence
   forgetting envelope, and doubly-exponential Newton–Schulz key whitening.
-/
