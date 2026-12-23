# LAB-27 — RNN/GRU state updates, padding masks and gradient clipping

**Topics:** D043, D044, D045, D047. **Compute:** CPU-only, standard Python. **Time:** 90–120 minutes.

## Learning objectives
1. Implement a scalar recurrent state with a persistent hidden value and known parameter sharing.
2. Ensure padded time steps do not alter the final hidden state or masked loss.
3. Implement a GRU update according to the documented retention-gate convention.
4. Clip a vector by its **global L2 norm** without rotating its direction.

## Step-by-step tasks
Open `starter.py`. Fill the four TODO functions: `rnn_states`, `gru_update`, `masked_mse`, `clip_global_norm`.

- For the recurrence, use `h_t = wx*x_t + wh*h_prev + bias`. This lab deliberately omits tanh so the arithmetic remains inspectable.
- For masking, an invalid time step copies `h_prev` forward. Zeroing the hidden state instead is not equivalent.
- For GRU, this lab uses `h_new = z*h_prev + (1-z)*candidate`; other texts may reverse gate symbols.
- For global clipping, multiply all gradient components by `min(1, threshold / norm)`; zero gradient remains zero.

Use `python3 -m unittest test_lab.py -v`. Test the reference by default, and see the incomplete starter fail using `LAB_TEST_TARGET=starter python3 -m unittest test_lab.py`.

## Expected results and independent exercises
For x=[2,4], wx=1, wh=.5, h0=0, states=[2,5]. With a false mask on the second step, both states equal 2. The vector [3,4] clipped to norm 2 becomes [1.2,1.6].

Extend to a tanh recurrence and a finite-difference gradient check; then compare long-sequence gradient magnitudes and explain why clipping does not fix vanishing gradients. Do not infer real-world sequence-model performance from toy arithmetic.
