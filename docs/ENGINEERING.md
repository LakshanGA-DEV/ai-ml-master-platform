# Engineering guide to the personal workspace

## Follow one assessment

The browser submits an explicit topic, achieved/possible score, passing percentage, rubric version and eligibility flag. Flask validates the loopback host, origin, token and body. The service starts BEGIN IMMEDIATE and checks the submission ID. It appends a timestamped assessment and any mistake/correction. If a session for that topic is open the assessment references it. An eligible assessment also appends a revision event. Only after the receipt and these records are all present does SQLite commit. If the process is killed before commit, restart recovers the last complete state. A retry that lost its HTTP response returns the existing result.

The learning state is derived from the activity log. The latest explicit status change determines current completion; past completion dates survive reopenings. Notes and practical projects cannot contribute extra assessment successes. Revision events act as a schedule history, with the newest event setting or clearing a due date. The default interval of one day after a failed eligible attempt and seven after a pass is an explicit planning heuristic.

## Storage map

| Migrations | Entities and integrity |
|---|---|
| 001 | Immutable 400-topic catalog and known seed edges, topic activity, operation receipts, indexed history and at most one open session per topic. |
| 002 | Projects with optimistic edit versions, milestones, tasks, technical timeline, reference URLs and unique topic links. Composite FKs enforce same-project milestones and related errors. |
| 003 | Experiment runs, immutable versioned academy packages and topic-bound resources. Entire experiment results, bins and manifests are stored as JSON in the run transaction so portable snapshots include them. |
| 004 | Milestone completion flag. Edit forms compare the previous item to detect stale updates. |
| 005 | Optional link between a learning record and its session, with same-topic enforcement. |
| 006 | Structured quizzes with answer keys in their own table, quiz sessions and responses, labs with progress, and capstones linked to projects. |

The migration ledger records ordered SQL checksums. Existing databases are backed up before upgrades. SQL changes and ledger updates commit together. Single-profile ownership and per-request connections simplify restart and maintenance. Settings can preview a merge in an in-memory clone. SQLite constraints, column allowlists, typed fields and content hashes provide separate checks. Checksums detect accidental changes; they do not authenticate an unknown publisher. The app accepts personal import JSON and inert academy text only.

## What does the estimate measure?

For comparable independent assessment occasions, a pass increments s and a failure increments f. The Beta(1+s,1+f) posterior has mean (1+s)/(2+s+f). Its interval comes from the 2.5% and 97.5% quantiles. Three passes and one failure give 4/6 = 0.667. Thirty passes and ten failures give 31/42 = 0.738 with a narrower interval. Both raw pass rates are 75%. The prior matters more with fewer observations. The UI displays unknown with no eligible evidence, and uses the latest eligible rubric and pass threshold. It keeps older incomparable attempts in history. Repeat-item independence and rubric consistency depend on correct user entry. This is a personal estimate under a small-sample model.

## Why a recommendation appears

Due reviews, revision-needed status, recorded errors on the latest failed attempt, weak eligible evidence, current study and catalog starts contribute explicit priorities. Starting suggestions consider known prerequisite completion. Unmapped edges carry no inferred mastery. Duration uses the topic’s median finished-session length or a 20-minute default. The original exact integer-minute knapsack maximizes total priority inside the budget. If two 20-minute activities fit and a third takes 30 minutes, the selected combination depends on their summed priorities. The explanation accompanies each selection. Model predictions from simulated learners do not enter this path.

## Why two ML operations are offered

**Benchmark reproduction.** The command line runs the spring and autumn evaluation. The workspace protocol retunes using grouped and temporal CV inside the base training slice, fits calibration on the calibration slice, then freezes the candidate and thresholds using the selection slice. The independent simulator creates 100 new learner trajectories of 24 sessions with a deterministic seed after selection. It draws latent ability, samples topics, and generates current outcomes from pre-session confidence, difficulty and strictly previous practice. Learners maintain separate histories. The simulator is visible and intentionally simple. Replaying a seed measures reproducibility, not independent confirmation.

The comparison includes dummy, first-attempt, L2 logistic variants, histogram boosting variants, Platt/isotonic calibration and an equal-weight blend. The manifest records source/data fingerprints, thresholds and split-ID hashes. Covariate shift diagnostics, calibration bins, cold-start metrics, timing and a learner-cluster bootstrap are included. Brier gain is baseline squared error minus candidate squared error on paired records. The promotion rule required at least 0.005 gain, a positive lower confidence bound and ranking/cold-start safeguards. The selected candidate was the baseline itself.

**Development feature comparison.** Choose a regularization strength. Compare logistic regression against the same model augmented with log attempt count, log elapsed days and squared difficulty offset. The preprocessor uses grouped out-of-fold empirical-Bayes estimates for missing history. Both models use the same train/calibration/selection periods. The report is exploratory; the final simulator is never invoked on this path. Increasing the number of logged experiments gives more opportunities to fit selection noise. A new production claim requires a new frozen evaluation.

For a predicted 0.8 pass followed by a failure, Brier loss is 0.64. A prediction of 0.3 followed by failure gives 0.09. ROC-AUC concerns rank ordering; calibration concerns whether observed pass frequencies match predicted probabilities. A reliability point at (0.7,0.5) indicates overprediction in that bin. Averages can conceal poor behavior on first attempts. Compare subgroup counts, interval widths and the overall distribution before interpreting a metric.

## Independent practice

1. Submit one real score, then retry an identical API submission ID. Predict the assessment count and inspect the export to check it.
2. Link a project to a topic. Complete a milestone and its tasks. Compare the activity log before and after and explain the foreign-key direction.
3. Score three eligible assessments and one practice retry under one rubric. Derive the posterior and verify the UI estimate. Change the rubric and explain which history remains comparable.
4. Back up a disposable profile, add a note, restore, then recover the pre-restore snapshot into a fresh profile. Identify where each version of the note lives.
5. Run the development ablation with two L2 strengths. Compare Brier, average precision and reliability. Write down which feature experiment you would freeze next before generating any new test set.
6. Inspect tests/test_personal.py. Explain why mutating calibration and selection labels must leave the CV summary unchanged while the selected calibrator may change.
