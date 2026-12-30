# AI/ML Mastery Platform

[![CI](https://github.com/LakshanGA-DEV/ai-ml-master-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/LakshanGA-DEV/ai-ml-master-platform/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

I started this project with a simple idea: instead of keeping my AI/ML notes, practice questions, progress and projects in different places, why not bring them together in one local workspace? What began as a mini-project gradually turned into a larger learning and engineering platform.

My goal is to learn concepts, apply them through code, understand where I need more practice, and track my progress over time. Everything runs on your own computer, and your learning history stays there.

**[See it in action](docs/media)**: screenshots of the main pages.

![Dashboard](docs/media/dashboard.png)

## Landing page

Open `/landing.html` in the running app. Everything on it moves and can be tried out.

![AI/ML Mastery Platform landing page](docs/media/landing-page.webp)

<details>
<summary>On a phone</summary>

<img src="docs/media/landing-page-phone.webp" alt="AI/ML Mastery Platform landing page on a phone" width="300">

</details>

## What's inside

| Learning resources | Count |
|---|---:|
| Topics, each with a lesson | 400 |
| Quiz questions with explanations | 1,310 |
| Coding labs with starter code and tests | 40 |
| Capstone project specifications | 12 |

- **Lessons and quizzes** across maths, Python and ML systems, machine learning, deep learning and agentic AI.
- **Progress tracking** with study sessions, notes, revision dates, streaks and mastery estimates that show their uncertainty.
- **Study plans** that fit the time you have and explain why each topic was picked.
- **Project workspace** for tasks, milestones and experiment notes.
- **ML Engineering Lab** that trains and compares models built from scratch in NumPy.
- **Backups**: snapshots, restore, and JSON or CSV export.

| Lesson | Quiz review |
| --- | --- |
| ![Lesson](docs/media/lesson.png) | ![Quiz review](docs/media/assessment.png) |
| **Projects** | **ML Engineering Lab** |
| ![Projects](docs/media/projects.png) | ![ML Engineering Lab](docs/media/model-lab.png) |

<details>
<summary>On a phone-sized screen</summary>
<img src="docs/media/mobile.png" alt="Mobile dashboard" width="300">
</details>

The screenshots come from the running app with a temporary demo profile.

## Run it

You need Python 3.11 or newer on macOS or Linux.

```bash
git clone https://github.com/LakshanGA-DEV/ai-ml-master-platform.git
cd ai-ml-master-platform
python3 -m venv .venv
.venv/bin/python -m pip install -e .
bash Launch.command
```

Your browser opens the workspace. On the first run, press **Install lessons** on the dashboard. After that it works offline. Press Ctrl+C in the terminal to stop.

To try it without touching your own progress:

```bash
bash Launch.command --home "$(mktemp -d)"
```

**Updating from an older version:** create a backup in Settings, then use **Import bundled Academy content**. Your notes and history stay.

## How it works

```mermaid
flowchart LR
    UI["Browser UI"] --> API["Flask API, this computer only"]
    API --> DB["SQLite: learning, quizzes, projects"]
    C["Lesson package, checked by SHA-256"] --> API
    DB --> REC["Study recommendations"]
    REC --> UI
    API --> W["Separate ML worker process"]
    D["Synthetic learning events"] --> W
    W --> DB
    DB --> B["Backups and exports"]
```

The server only accepts requests from its own address, needs a token for every change, and checks quiz answers on the server, so answers never reach the page early. More in the [engineering guide](docs/ENGINEERING.md).

## The model

The question: *before a study session starts, how likely is the learner to pass it?* Version 2.3 adds what earlier sessions say about the learner, such as whether they pass harder topics than expected. Only sessions that finished before the current one are used.

Results on 30 learners the model never trained on:

| | Before | Now | Change (95% interval) |
|---|---:|---:|---:|
| Brier score (lower is better) | 0.2152 | **0.2109** | −0.0043 (−0.0065 to −0.0024) |
| ROC-AUC | 0.7164 | **0.7313** | +0.0149 (+0.0101 to +0.0188) |
| Average precision | 0.6622 | **0.6787** | +0.0165 (+0.0032 to +0.0253) |
| Accuracy | 66.3% | 66.5% | no clear change |
| Calibration error (lower is better) | 0.0570 | 0.0616 | slightly worse |

The gain is real but small. This test group has been scored before with earlier versions, so treat it as held-out, not blind. Pass and fail in this data are partly random, which limits every model. The learners are synthetic, so these numbers say nothing about real students. The personal study recommendations use your own quiz results and revision dates, not this model. Full results are in the [model report](docs/MODEL_REPORT.md).

## Tests

```bash
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m unittest discover -s tests
```

GitHub Actions also checks every lesson, question and lab, compares the metrics with scikit-learn, and clicks through the app in a real browser.

Rebuild the model results with `.venv/bin/python -m adaptive_ml_lab run-all`.

## Project layout

```text
src/adaptive_ml_lab/    ML pipeline and the local app (personal/)
academy_content/        Lessons, questions, labs, capstones and their checks
data/                   Topic list and synthetic learning events
research/               Topic notes, derivations and sources
outputs/                Model results and plots
docs/                   Guides, model report and screenshots
scripts/                Browser check, metric check and research check
tests/                  Automated tests
```

New to the code? Start with the [learning guide](docs/LEARNING_GUIDE.md). To add your own lessons, see the [import format](docs/CONTENT_IMPORT.md).

## Known limits

- The lessons and derivations pass automatic checks but have not been reviewed by an independent teacher.
- In many multiple-choice questions the correct option is also the longest, which can give it away.
- Written answers need a person to grade them.
- 17 deep learning examples need PyTorch, which is not installed by default.
- It is tested on Linux. Safari on macOS has not been checked.
- One person per profile. It is a local app, not a hosted service.

## License

MIT, see [LICENSE](LICENSE). MathJax is bundled under the [Apache License 2.0](licenses/MathJax-LICENSE.txt).
