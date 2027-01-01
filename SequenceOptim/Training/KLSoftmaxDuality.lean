import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF
import SequenceOptim.Training.KLSoftmaxDuality.PinskerAndDrift
import SequenceOptim.Training.KLSoftmaxDuality.DPOHodge
import SequenceOptim.Training.KLSoftmaxDuality.CondorcetDPOHodgePinsker

/-!
# Legendre–Fenchel Softmax Duality, Pinsker's Inequality and DPO Hodge Cancellation

Thin umbrella re-exporting Gibbs/Legendre–Fenchel softmax duality and tilted-prior RLHF,
Pinsker's inequality with sharpness and RLHF output-drift ceilings, DPO implicit-reward
partition and 4-corner `DiscreteHodge` cancellation, and Condorcet preference holonomy
with Onsager housekeeping EPR, uniform `(r, β)` Pinsker excess-risk floors, and held-out
pair false equilibria.
-/
