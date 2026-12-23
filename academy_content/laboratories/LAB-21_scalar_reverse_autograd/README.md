# LAB-21 — Scalar Reverse-Mode Automatic Differentiation
**Topics:** D012, D013, D014 | **Compute:** CPU only | **Duration:** 70 minutes

## Learning objectives
Implement a scalar computation graph, topological reverse traversal, derivative accumulation at branch points, and ReLU. Explain why `x*x + 3*x` requires combining gradient contributions from both appearances of `x`.

## Instructions
1. Run `python3 -m unittest test_lab.py -v` to observe the initial failing starter.
2. In `starter.py`, implement `Value.__add__`, `Value.__mul__`, `Value.relu` and `Value.backward` using the chain rule; reverse traversal must visit each node only after its children.
3. Ensure a repeated variable accumulates all downstream derivatives; check `f=x*x+3*x+1` at `x=2`, where `f=11` and `df/dx=7`.
4. Implement zero derivative for negative ReLU inputs and preserve the chosen derivative convention at zero.
5. Compare your analytical gradient with centered finite differences for five seeded inputs using `data_generator.py`.

## Debugging checklist
- Does every parent receive `+=`, not `=`?
- Are nodes in reverse topological order during `backward`?
- Are forward values independent of gradient initialization?
- Does a shared leaf appear once in the traversal but receive multiple local contributions?

## Extensions
Add subtraction, division and scalar power with derivative tests. Explore how a second backward call should reset accumulated gradients or be explicitly forbidden.
