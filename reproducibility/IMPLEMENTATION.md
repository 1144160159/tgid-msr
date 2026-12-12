# Implementation Overview

The unified `tgid/` package is imported by both `replay.py` and `tests/`. In `tgid/spectral.py`, the readout stores a class multiplier $m$ so that the effective spectral rank in `five_shot_weights.csv` is $r = mK + 1$ (for BoT: $m = 1, K = 5, r = 6$).

| Component | Module |
|---|---|
| Source detector and flow encoding | `tgid/foundation.py`, `tgid/encoder.py`, `tgid/networks/foundation/` |
| Margin-guarded class-pair update (Eq. 4, Prop. 1) | `tgid/networks/foundation/pair_refinement.py` |
| TabICLv2 support-fold statistical reference (Eq. 6) | `tgid/networks/support/statistics.py` |
| Jackknife-gated pairwise transfer & HodgeRank (Eqs. 5–7) | `tgid/class_pair_adaptive_transfer.py`, `tgid/networks/transfer/` |
| Support context & relation aggregation | `tgid/networks/support/` |
| Reduced-QR multi-relation spectral rectification (Eqs. 8–9) | `tgid/spectral.py` |

Runtime hyperparameters are loaded from `configs/release.json` and the trained checkpoint. Deterministic scatter execution can be enabled via `TGID_MSR_DETERMINISTIC_SCATTER`.
