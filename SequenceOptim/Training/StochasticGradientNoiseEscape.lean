import SequenceOptim.Training.StochasticGradientNoiseEscape.EdgeOfStability
import SequenceOptim.Training.StochasticGradientNoiseEscape.StochasticNoetherDrift
import SequenceOptim.Training.StochasticGradientNoiseEscape.PolyakLojasiewiczBridges

/-!
# Edge-of-Stability `2/L` Bifurcation, Stochastic-Noise `O(η²)` Noether Drift & PL Unification

Thin barrel re-exporting all three submodules of `SequenceOptim.Training.StochasticGradientNoiseEscape`:
- `EdgeOfStability`: exact `L`-smooth descent lemma, `2 / L` trichotomy, and cellular-sheaf sharpness;
- `StochasticNoetherDrift`: exact finite-batch matrix bias–variance and `O(η²)` Noether imbalance drift;
- `PolyakLojasiewiczBridges`: PL linear convergence and `DeltaNetKaczmarzICL` / forced-sheaf bridges.
-/
