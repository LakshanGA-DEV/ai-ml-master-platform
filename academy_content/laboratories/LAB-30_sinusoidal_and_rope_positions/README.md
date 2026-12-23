# LAB-30 — Sinusoidal and rotary positional encoding from scratch

**Topics:** D054–D057. **Compute:** CPU only, Python standard library. **Time:** 90 minutes.

## Goals and conceptual foundations
- Derive paired sin/cos positions with frequency `base**(-2*i/d)` for even dimension `d`.
- Implement RoPE as an independent 2D rotation for each neighboring feature pair.
- Demonstrate that rotating the same vector preserves L2 length.
- Confirm relative-position dot-product behavior: applying rotation by p to one vector and q to the other is equivalent to applying relative rotation p−q to the first.

## Exercises
Finish `starter.py`: `sinusoidal_position`, `rope_rotate`, `dot` and `norm_sq`. Do not copy the reference until after attempting the tests. Use standard `math` only. Reject odd width and invalid position inputs, rather than silently truncating a feature.

Run `python3 -m unittest test_lab.py -v`. Deliberately vary position and width and explain which identities are mathematical and which are empirical design choices.

## Numerical check
At position 0 and width 2, sin/cos encoding is `[0,1]`. Rotate `[1,0]` by π/2 at unit frequency and expect approximately `[0,1]`. The rotation preserves norm squared 1. This is an identity, not evidence that a trained Transformer uses positions successfully.

## Extensions
Add learned absolute position tables and examine how they differ from RoPE on lengths beyond training. Compare CPU runtime for 1,000 positions and report the representation size without claiming model quality from the table alone.
