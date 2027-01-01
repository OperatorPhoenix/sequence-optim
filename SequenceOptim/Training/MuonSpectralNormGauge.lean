import SequenceOptim.Training.MuonSpectralNormGauge.SpectralPolarSteepestDescent
import SequenceOptim.Training.MuonSpectralNormGauge.OrthogonalEquivarianceAndInvertibility
import SequenceOptim.Training.MuonSpectralNormGauge.NewtonSchulzConvergence
import SequenceOptim.Training.MuonSpectralNormGauge.MuonLoRABalancingBridge

/-!
# Muon Spectral-Norm Steepest Descent, Newton–Schulz Polar Convergence & `O(m) × O(n)` Gauge Equivariance

Thin barrel re-exporting all four submodules of `SequenceOptim.Training.MuonSpectralNormGauge`:
- `SpectralPolarSteepestDescent`: spectral operator norm, polar steepest descent, `LoRAGaugeOptimality` bridge, `√r` sandwich;
- `OrthogonalEquivarianceAndInvertibility`: `O(m) × O(n)` equivariance, `O(2)` sign-update breaking, Pre-Norm bijectivity retention;
- `NewtonSchulzConvergence`: 3rd/5th-order Newton–Schulz defect identities and matrix polar convergence on `(0, √3)`;
- `MuonLoRABalancingBridge`: exact `O(η²)` rectangular LoRA cancellation, all-orders aligned SVD self-balancing, and `4 : 1` FFN witness.
-/
