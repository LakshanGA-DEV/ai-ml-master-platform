# AI/ML Mastery Platform

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

I started this project with a simple idea: instead of keeping my AI/ML notes, practice questions, progress and projects in different places, why not bring them together in one local workspace? What began as a mini-project gradually turned into a larger learning and engineering platform.

My goal is to learn concepts, apply them through code, understand where I need more practice, and track my progress over time. I developed the project with AI assistance while exploring machine learning, mathematics, system design and reliable software engineering.

> **Source publication:** the 829-file source archive is prepared and checksum-verified, but its import into this repository is pending. The instructions below apply once the source has been imported.

## What's inside

| Learning resources | Inventory |
|---|---:|
| Curriculum topics and lessons | 400 |
| Assessment questions | 1,310 |
| Downloadable coding labs | 40 |
| Capstone project specifications | 12 |

- An offline-first learning dashboard with Navy UI, topic reader, assessments and progress analytics.
- Evidence-based study recommendations, notes, revision and a project workspace.
- Local SQLite persistence, versioned educational content, backup and recovery.
- A reproducible synthetic ML benchmark with calibration and leakage-aware evaluation.
- Research dossiers and worked mathematical examples.

## Interface

<!-- SOURCE_MEDIA_START -->
Actual Navy Edition screenshots (dashboard, lesson reader, assessment, projects and mobile) are included in the verified archive. They will be displayed here once the source import succeeds. The screenshots use a disposable demonstration profile, not personal records.
<!-- SOURCE_MEDIA_END -->

## System architecture

```mermaid
flowchart LR
    UI["Browser UI · Navy workspace"] --> API["Loopback Flask API"]
    API --> DB["SQLite · learning, progress, projects"]
    API --> AC["Versioned Academy content"]
    AC --> DB
    DB --> REC["Evidence-based recommendations"]
    REC --> UI
    API --> W["Isolated ML experiment worker"]
    D["Curriculum and synthetic events"] --> W
    W --> E["Evaluation and calibration"]
    E --> DB
    DB --> B["Local backups and recovery"]
```

## Technology stack

| Layer | Tools |
|---|---|
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript, local MathJax |
| Persistence | SQLite |
| ML | NumPy, Pandas, SciPy, logistic regression, gradient boosting, calibration |
| Visualization | Matplotlib and browser charts |
| Verification | unittest, pytest, JSON Schema, GitHub Actions |

## Run locally after source import

Use Python 3.11 or newer. On macOS and Linux:

```bash
git clone https://github.com/LakshanGA-DEV/ai-ml-master-platform.git
cd ai-ml-master-platform
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip check
bash Launch.command
```

Open the loopback URL printed in Terminal. Press Ctrl+C to stop the server. Initial installation requires internet access; the application is designed to work locally afterward.

For a new workspace, go to **Settings and Backups → Neon academy → Import bundled Academy content**, using package `neon.academy` and version 1. Back up an existing profile before importing a newer version.

For a disposable preview without touching your own progress:

```bash
bash Launch.command --home "$(mktemp -d)"
```

## Repository layout after source import

```text
src/adaptive_ml_lab/      Python ML pipeline and local application
academy_content/          Lessons, questions, labs and capstones
research_package_v1_2/    Research dossiers and source registry
data/                     Curriculum and synthetic benchmark data
tests/                    Automated regression checks
verification/             Selected test evidence and UI screenshots
docs/                     Architecture and release documentation
.github/workflows/        Source import, testing and visual evidence
```

## Tests and evidence

After installation:

```bash
.venv/bin/python -m pip install -e '.[dev]' jsonschema
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m unittest discover -s tests -v
```

The recorded Navy Edition Linux regression run passed 79 tests and its browser interaction harness passed 18 checks. These are prior release results, not a claim of a passing GitHub Actions run. See [Actions](https://github.com/LakshanGA-DEV/ai-ml-master-platform/actions) for current workflow status.

Native macOS/Safari acceptance remains pending. Synthetic ML evaluation does not establish accuracy for real learners; numerical checks are not formal proof or independent educational review. Open-ended questions require human or self-review. Labs run outside the web server, and capstones are project specifications rather than completed applications.

## License

Original project code is MIT-licensed; see [LICENSE](LICENSE). Third-party components retain their own licenses. Prebuilt executables, dependency wheels, personal databases, credentials and generated model pickles are excluded from the source distribution.
