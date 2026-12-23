# LAB-32 — Deterministic subword BPE tokenizer

**Topics:** D052–D054. **Compute:** CPU-only, Python standard library. **Time:** 90–120 minutes.

## Learning objectives
- Learn adjacent-pair statistics without crossing word boundaries.
- Break frequency ties deterministically using lexicographic pair order.
- Record merges in order and apply them to each word without retraining at inference.
- Verify that joining resulting subwords reconstructs the source word exactly.

## Assignment
Implement `pair_counts`, `merge_once`, `train_bpe`, `encode_word`, `decode_word` in `starter.py`.

Each training example is a string and represents one word. This simplified educational BPE deliberately omits byte-level Unicode handling and vocabulary special tokens; do not use it as an interoperable production tokenizer.

The reference merges the most frequent adjacent pair across the current tokenized training corpus on each iteration. A merge replaces all **non-overlapping** occurrences of that pair in each word. If there are no pairs, stop. A zero-merge model returns individual characters.

Use `python3 -m unittest test_lab.py -v`. Verify that `starter.py` fails before implementation and the reference passes.

## Worked example
For word `low`, the initial tokens are `[l,o,w]`. Given merge list `[(l,o),(lo,w)]`, encoding applies `l+o→lo` and then `lo+w→low`.

## Independent practice
Train on `['low','lower','lowest']`, inspect the learned merge order and rebuild the same tokenizer from stored merges. Try punctuation, repeated letters and Unicode combining marks. Document normalization policy before treating the model as production-ready.
