# CAP-05 — From-Scratch Reverse-Mode Automatic Differentiation & Mini Deep Learning Framework

## 1. Real-World Problem Definition
Modern deep learning frameworks (PyTorch, JAX) abstract away reverse-mode automatic differentiation, computational graph management, broadcasting gradient reductions, and numerical stability tricks. Without understanding how reverse-mode autodiff works under the hood, engineers struggle to debug subtle silent failures: broken gradient flow through broadcasting or reshaping, exploding/vanishing gradients, NaN losses in `log-softmax` or `LayerNorm`, memory leaks from retained computation graphs, and incorrect custom VJP (vector-Jacobian product) rules.

Your mission is to engineer a clean, modular, NumPy-backed reverse-mode automatic differentiation engine (`Tensor` + dynamic DAG + topological backprop) and build a complete mini neural network library (`Linear`, `LayerNorm`, `ReLU`, `GELU`, `CrossEntropyLoss`, `SGD+Momentum`, `AdamW`, `CosineAnnealingLR`) verified against finite-difference numerical gradients and trained end-to-end on CPU benchmarks.

## 2. Functional Requirements
1. **Dynamic Computational Graph (`Tensor`)**: Support `data` (`np.ndarray`, float64/float32), `grad`, `requires_grad`, `_parents`, and `_backward` closures with topological-sort reverse-mode `backward()`.
2. **Broadcast-Aware Primitive Ops**: Implement elementwise (`+`, `-`, `*`, `/`, `**`, `exp`, `log`, `tanh`, `relu`), reductions (`sum`, `mean`, `max` with `axis`/`keepdims`), shape ops (`reshape`, `transpose`, slicing), and matrix multiplication (`matmul` / `@`), correctly summing gradients along broadcasted dimensions.
3. **Numerically Stable Compound Ops**: Implement fused `log_softmax` and `cross_entropy_loss` using the log-sum-exp shift invariant, plus `LayerNorm` with exact analytic backward pass.
4. **Module & Optimizer Abstractions**: Implement `Module` parameter registration (`parameters()`, `zero_grad()`, `train()/eval()`), `Linear` (He/Xavier init), `Sequential`, `MLP`, `SGD` (with momentum and decoupled weight decay), and `AdamW` (with bias correction and gradient-norm clipping).
5. **Automated Finite-Difference Gradcheck**: Provide a general `gradcheck(fn, inputs, eps=1e-6, rtol=1e-4)` utility comparing analytic reverse-mode gradients against central finite differences.
6. **End-to-End CPU Training Benchmarks**: Train and evaluate models on (a) non-linear 2D spiral classification, (b) synthetic multi-class tabular classification, and (c) a tiny character-level bigram/MLP language model.

## 3. Nonfunctional Requirements
- **Numerical Accuracy**: Every primitive and compound op must pass central finite-difference `gradcheck` in `float64` with relative error $< 10^{-6}$ (and absolute error $< 10^{-7}$).
- **Zero External DL Dependencies**: Rely strictly on Python standard library and `numpy` (no PyTorch, TensorFlow, JAX, or Autograd).
- **Graph Hygiene**: Calling `backward()` must accumulate gradients cleanly when a node is used multiple times (fan-out DAGs), handle `requires_grad=False` leaves without allocating unnecessary grads, and support a `no_grad()` context manager for inference.
- **CPU Speed**: Full test suite plus 200-epoch spiral MLP training must run in under 15 seconds on a single CPU core.

## 4. Architecture and Workflow Diagram
```text
[Input np.ndarray] ──► [Tensor(data, requires_grad=True)]
                              │
                              ▼ (Forward Pass builds Dynamic DAG)
              [Ops: MatMul, Add(Broadcast), LayerNorm, GELU, LogSoftmax]
                              │
                              ▼
                    [Scalar Loss Tensor]
                              │
                              ▼ (loss.backward(): Post-Order DFS Topological Sort)
              [Reverse-Mode VJP Propagation: node.grad += vjp(out.grad)]
                              │
                              ▼
         [Grad Clipping (L2 norm)] ──► [Optimizer.step() (SGD / AdamW)]
                              │
                              ▼
           [zero_grad() & Next Minibatch / Evaluation under no_grad()]
```

## 5. Data Structures and Algorithm Choices
- **DAG Node Representation**: Each `Tensor` stores a tuple of parent `Tensor` references and a lightweight `_backward` closure capturing only minimal tensors needed for the VJP.
- **Iterative or Safe Post-Order DFS Topological Sort**: Build topological ordering using a `visited` set of object IDs (`id(node)`) so diamond graphs (where tensor $x$ feeds two branches $a = f(x)$ and $b = g(x)$ that later merge in $z = h(a, b)$) visit $x$ only after both $a$ and $b$ have accumulated into `x.grad`.
- **Unbroadcast Helper**: Given gradient `g` of shape $S_{\text{out}}$ and target input shape $S_{\text{in}}$, sum over leading prepended axes first, then sum with `keepdims=True` over every axis where $S_{\text{in}}[k] == 1$ and $S_{\text{out}}[k] > 1$.
- **Optimizer State**: Store per-parameter first/second moments (`m`, `v`) keyed by `id(param)` inside `AdamW` without polluting `Tensor` objects.

## 6. Required ML/DL Concepts and Mathematics
1. **Reverse-Mode Chain Rule (VJP)**: For scalar loss $\mathcal{L}$ and node $u$ with children $v \in \text{ch}(u)$,
   $$\bar{u} \equiv \frac{\partial \mathcal{L}}{\partial u} = \sum_{v \in \text{ch}(u)} \left(\frac{\partial v}{\partial u}\right)^T \bar{v}.$$
2. **Matrix Multiplication VJP**: For $C = A B$,
   $$\bar{A} = \bar{C} B^T, \qquad \bar{B} = A^T \bar{C}.$$
3. **Log-Sum-Exp & Cross-Entropy Gradient**: For logits $\mathbf{z}$ and one-hot target $\mathbf{y}$, with $m = \max_j z_j$,
   $$\text{LSE}(\mathbf{z}) = m + \log \sum_j e^{z_j - m}, \qquad \frac{\partial \mathcal{L}_{\text{CE}}}{\partial \mathbf{z}} = \text{softmax}(\mathbf{z}) - \mathbf{y}.$$
4. **AdamW Decoupled Weight Decay**: At step $t$,
   $$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,$$
   $$\hat{m}_t = \frac{m_t}{1-\beta_1^t},\quad \hat{v}_t = \frac{v_t}{1-\beta_2^t},\quad \theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}.$$
5. **Central Finite-Difference Verification**:
   $$\frac{\partial \mathcal{L}}{\partial x_i} \approx \frac{\mathcal{L}(x + \epsilon e_i) - \mathcal{L}(x - \epsilon e_i)}{2\epsilon} + O(\epsilon^2).$$

## 7. Dataset and Evaluation Plan
- **Gradcheck Suite**: Randomized `float64` tensors covering scalar, 1D, 2D, and 3D broadcast shapes, diamond DAGs, repeated-use nodes, `LayerNorm`, `GELU`, and `CrossEntropyLoss`.
- **Benchmark 1 (3-Class 2D Spiral)**: 300 points (3 arms $\times$ 100), 80/20 stratified split; 3-layer MLP (`2 -> 32 -> 32 -> 3`) must reach $\ge 94\%$ validation accuracy.
- **Benchmark 2 (Synthetic Tabular Multi-Class)**: 600 samples, 12 features, 4 classes with non-linear interactions; MLP + `LayerNorm` + `AdamW` must beat a linear softmax baseline by $\ge 12$ percentage points on validation accuracy.
- **Benchmark 3 (Optimizer Convergence Comparison)**: Compare `SGD`, `SGD+Momentum`, and `AdamW` on identical initialization and batch order, logging loss curves and gradient norms.

## 8. Implementation Milestones
1. **Milestone 1 — Core `Tensor`, Topological Backprop & Broadcast VJPs**: Implement `Tensor`, `unbroadcast`, arithmetic, reductions, `matmul`, `reshape`/`transpose`, and `no_grad()`.
2. **Milestone 2 — Finite-Difference `gradcheck` & Stable Compound Ops**: Implement central-difference `gradcheck`, fused `log_softmax`/`cross_entropy`, `ReLU`, `GELU`, and `LayerNorm`; achieve 100% gradcheck pass rate.
3. **Milestone 3 — `Module` System & Optimizers**: Implement `Linear`, `Sequential`, `SGD` (momentum), `AdamW`, global L2 gradient clipping, and `CosineAnnealingLR`.
4. **Milestone 4 — End-to-End Benchmarks & Diagnostic Suite**: Run spiral and tabular training benchmarks, verify loss convergence and numerical stability under extreme logits ($\pm 500$), and emit training reports.

## 9. Testing and Debugging Requirements
- **Diamond DAG & Multi-Use Accumulation Test**: Verify $y = x \cdot x + 3x$ produces exact gradient $2x + 3$ (catching overwrite bugs `grad = ...` vs `grad += ...`).
- **Broadcasting Reduction Test**: Verify gradients when adding `(4, 3, 5) + (1, 3, 1)` and `(4, 3) * (3,)` match numerical finite differences to $< 10^{-6}$.
- **Extreme Logit Stability Test**: Pass logits scaled by $10^3$ into `cross_entropy_loss` and assert finite loss and finite gradients (zero `NaN`/`inf`).
- **`no_grad()` Isolation Test**: Assert operations inside `with no_grad():` create leaves with `requires_grad=False` and empty `_parents`.

## 10. Performance and Reliability Criteria
- 100% of implemented ops pass `gradcheck` in `float64` with relative error $< 10^{-6}$.
- 3-class spiral MLP converges to $\ge 94\%$ validation accuracy within 250 epochs in $< 5\text{ s}$ on CPU.
- `AdamW` decoupled weight decay test confirms L2 shrinkage is invariant to gradient scaling (unlike coupled L2 regularization in vanilla Adam).
- Zero memory retention across epochs when calling `zero_grad()` and detaching logged scalar metrics.

## 11. Independent Extension Tasks
1. **Scaled Dot-Product Attention & Mini Transformer Block**: Extend your `Tensor` engine with batched 3D `matmul`, causal masking, and multi-head self-attention, verified via `gradcheck`.
2. **Gradient Checkpointing (Activation Rematerialization)**: Implement a `checkpoint(fn, *args)` wrapper that discards intermediate activations during forward pass and recomputes them during `backward()`, measuring peak memory reduction vs. compute overhead.
3. **Second-Order Derivatives (Hessian-Vector Products)**: Refactor `_backward` to record backward ops as `Tensor` operations themselves so `grad(grad(loss))` computes exact Hessian-vector products.

## 12. Grading Rubric
| Criterion | Unsatisfactory (0–59%) | Proficient (60–84%) | Mastery (85–100%) |
|---|---|---|---|
| **Autodiff Engine Correctness** | Fails on diamond DAGs, broadcasting, or gradient accumulation. | Core ops and topological sort work on standard MLPs. | All primitive + compound ops pass `float64` `gradcheck` ($<10^{-6}$) including complex broadcasts and `no_grad()`. |
| **Numerical Stability** | Overflows or produces `NaN` on large logits or `LayerNorm`. | Stable `log_softmax` implemented; basic stability tests pass. | Fused `log_softmax`/`CrossEntropy`, exact `LayerNorm` VJP, and extreme-logit stress tests all pass cleanly. |
| **Optimizer & Training Architecture** | Hardcoded training loop with broken momentum or coupled Adam L2. | Clean `Module`, `Linear`, `SGD`, and `AdamW` abstractions. | Decoupled `AdamW`, gradient clipping, LR scheduling, and reproducible convergence benchmarks beating baselines. |
| **Code & Verification Rigor** | Sparse tests or external autodiff libraries imported. | Pure NumPy with unit tests for major layers. | Modular pure-NumPy package, comprehensive gradcheck + edge-case tests, and clear benchmark diagnostics. |
