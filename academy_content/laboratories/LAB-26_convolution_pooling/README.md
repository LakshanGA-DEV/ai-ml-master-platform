# LAB-26 — Two-dimensional cross-correlation and max pooling from scratch

**Topics:** D033, D034, D035, D036. **Duration:** 100–140 minutes. CPU-only standard Python.

## Objectives
- Implement a 2D single-channel *cross-correlation* operation, as used by many DL libraries' `Conv2d`; distinguish this from mathematical kernel-reversed convolution.
- Apply zero-padding and positive integer stride. Reject invalid shapes or stride values.
- Implement non-overlapping max pooling with a window and stride.

## Contract
`conv2d(image,kernel,stride=1,padding=0)` returns a rectangular list-of-lists. No output if kernel is larger than padded input: raise ValueError. Padding must be nonnegative. `max_pool2d(image,size=2,stride=2)` returns maxima over complete windows only.

## Reproducible commands
`python3 -m unittest test_lab.py -v` to verify the reference.
`LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v` should fail until students implement functions.

## Extensions
Compare pure-Python results to PyTorch `torch.nn.functional.conv2d` using the same weights and zero bias. Explain why stride 2 can destroy a one-pixel defect even when a downstream classifier trains successfully.

