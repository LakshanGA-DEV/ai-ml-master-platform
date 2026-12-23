# Lesson package

400 lessons, 1,310 questions with separate solutions, 40 coding labs and 12 capstone specifications.

Check everything and rebuild `manifest.json` after an edit:

```bash
pip install jsonschema
python validators/run_all_validators.py
```

The checks cover JSON schemas, topic IDs, duplicate content, the prerequisite graph, every lesson's numerical check, every lab (the reference solution must pass and the starter must fail) and SHA-256 hashes.

## Known limits

- Numerical checks confirm worked examples. They are not formal proofs, and the 80 derivations have not been reviewed by an independent mathematician.
- The 380 edges in `prerequisite_maps/proposed_curriculum_edges.csv` are suggestions that still need review. Only the 60 seed edges are used for prerequisites.
- Open-ended questions need a person to grade them.
- 17 deep learning examples need PyTorch, which the app does not install: D021–D027, D029–D036, D039 and D040.
- Pacing and difficulty have not been tested with real learners.
