# LAB-22 — Two-Layer MLP: Forward, Backward and Numerical Gradient Checking
**Topics:** D003, D004, D010, D012, D013 | **Compute:** CPU only | **Duration:** 90 minutes

## Goal
Derive and implement a 2-input, 2-hidden-neuron ReLU MLP predicting one scalar with half-squared-error loss. Use simple Python lists so every dimension and derivative remains visible.

## Steps
1. Implement `forward(x,w1,b1,w2,b2)` with 2x2 `w1`, 2-element `b1` and `w2`, scalar `b2`. Return `(prediction, hidden_activations, hidden_preactivations)`.
2. Implement `gradients` of `0.5*(prediction-target)**2` with respect to `w1`, `b1`, `w2`, and `b2`.
3. Confirm the derivative at ReLU-inactive neurons is zero.
4. Run `python3 -m unittest test_lab.py -v` before and after completing the starter.
5. Compare analytical `dw1[0][0]` with a centered finite difference.

## Extension
Add a minibatch mean loss, then compare gradient averaging versus summing. Explain why the learning rate may need adjustment if you accidentally sum across batch elements.
