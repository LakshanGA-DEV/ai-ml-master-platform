# Lesson package format · schema 1.0.0

The app reads `manifest.json` first, checks every file against its SHA-256 hash, then imports the content into SQLite. Importing never runs code from the package and never changes learning history.

## Identifiers

| Entity | Pattern | Example |
|---|---|---|
| Topic | `^[MDXEA][0-9]{3}$` | `M038` |
| Question | `^Q-[MDXEA][0-9]{3}-[0-9]{2}$` | `Q-M038-01` |
| Lab | `^LAB-[0-9]{2}$` | `LAB-01` |
| Capstone | `^CAP-[0-9]{2}$` | `CAP-01` |

Topic IDs come from `data/curriculum_400.csv` and are never renamed.

## Files

1. `catalog/topics_400.csv`: the 400 topics with depth and learning tiers.
2. `prerequisite_maps/`: verified seed edges and proposed edges, kept apart. Proposed edges stay flagged `requires_human_review=true`.
3. `lessons/json/<track>.json` and `lessons/markdown/<track>/<topic>.md`: 12-section lessons.
4. `assessments/<track>_questions.json` and `solutions/<track>_solutions.json`: kept separate so answers never reach the page before submission. Each question has a `grading_mode` of `objective_auto` or `rubric_human_review`.
5. `laboratories/LAB-XX_<slug>/` and `capstones/CAP-XX_<slug>.md`.

## Versions

Patch: new content or corrections with the same fields. Minor: new optional fields. Major: breaking changes.
