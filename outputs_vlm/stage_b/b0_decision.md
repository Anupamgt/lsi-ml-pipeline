# Checkpoint B0 decision

**Decision (user, 2026-09-29): NO-GO / at most WEAK for frozen EO imagery at Aizawl. Proceed to B1 with the mapped-inventory framing.**

- The pre-registered rule (`b0_probe.md`) returned GO: matched ratio-5 probe AUC 0.634 (Prithvi) and 0.653 (Clay), with CI lower bounds ≈ 0.51.
- The post-hoc check (`b0_context_check.md`, not pre-registered) shows why that verdict doesn't hold. The built-up share of the 6.7 km chip window alone scores AUC 0.69–0.72 on the same matched sets, higher than either probe. With negatives re-matched on it, the probes fall to 0.54–0.61 (CIs include 0.5).
- 17 of 22 positives predate the only available imagery (2016-02-04), so residual signal may partly be scar detection.

Consequences for Stage B:
1. Aizawl's 22 news-reported points cannot establish physical susceptibility. Training uses mapped inventories elsewhere (B2); Aizawl is evaluated once per frozen design.
2. Negatives are matched on land cover **at the point and at the chip scale** (built-up share of the window), plus a terrain envelope.
3. A **chip-scale built-up-share rule** joins the built-up rule as a standard baseline next to every result.
4. The factor branch leads (`WEAK` path); frozen imagery embeddings enter as an ablated extra branch. B6 (encoder fine-tuning) is deprioritised.
