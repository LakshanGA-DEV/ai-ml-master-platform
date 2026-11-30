# Adaptive AI/ML Learning & Engineering Platform

I started this project with a simple idea: instead of keeping my AI/ML notes, practice questions, progress and projects in different places, why not bring them together in one local workspace? What began as a mini-project gradually turned into a much larger learning platform.

The goal is to learn concepts, apply them through code, understand where I need more practice, and track my own progress over time. I developed this project with AI assistance and use it as a way to explore machine learning, mathematics, system design and software engineering.

> Repository setup: the verified source distribution is prepared. The full source, screenshots and detailed setup instructions will appear here after the one-time source import completes.

## What it does

- A searchable 400-topic curriculum covering mathematics, machine learning, deep learning, Python/ML systems and agentic AI.
- 1,310 questions with separate solutions, objective grading and human-review rubrics for open-ended answers.
- 40 downloadable coding labs and 12 capstone project specifications.
- Learning history, notes, revision suggestions, progress analytics and an independent project workspace.
- A machine learning experimentation pipeline with calibration, leakage-aware evaluation and reproducible synthetic data.
- Local SQLite persistence, backups, recovery and versioned Academy updates.
- A responsive navy interface with locally rendered mathematical notation.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Backend | Python, Flask |
| Frontend | JavaScript, HTML, CSS |
| Data & ML | NumPy, Pandas, SciPy; logistic regression, gradient boosting, Platt and isotonic calibration |
| Database | SQLite |
| Visualization | Matplotlib, local MathJax, browser charts |
| Verification | unittest, pytest, JSON Schema; optional browser test harness |

## What I learned and what is still open

Building this helped me explore how a learning application can combine ML evaluation, prerequisite graphs, database migrations, local APIs, UI design and automated testing. I want to use the platform to build genuine understanding, not just finish a checklist of topics.

The Navy Edition's recorded Linux regression run passed 79 tests. The UI interaction harness passed 18 checks using a test bridge; native macOS/Safari acceptance of this exact release remains pending. The ML benchmark uses synthetic data, not evidence of real-student predictive accuracy. Numerical checks are not formal proof verification or independent educational review. Some examples require optional PyTorch, and open-ended answers require human or self-review. Labs run outside the web server; capstones are build specifications, not finished applications.

## Repository notes

This is intended to be a source distribution. Prebuilt executables, bundled Python wheels, generated model pickles, raw test logs and personal workspace data are excluded. The full project is designed to run locally without a paid API or cloud account.
