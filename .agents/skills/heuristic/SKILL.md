---
name: heuristic
description: Discover, compare and validate reusable Python solvers for measurable repeated tasks. Use for heuristic learning, symbolic formula search, algorithm or policy discovery, or requests to find a low-cost executable alternative to repeated inference. MNIST 손글씨 분류, 로봇 손 펜 회전, 수식·휴리스틱·제어 정책·알고리즘을 실험으로 탐색하고 검증할 때 사용한다.
---

# Heuristic

Deliver a small executable solver and evidence of when it works. Use the user's language. Never claim an experimental result without running it.

## Start from a goal in plain language

A request such as “$heuristic MNIST 손글씨를 읽는 가장 작은 프로그램을 찾아줘” or “$heuristic 로봇 손이 떨어지는 펜을 잡아 돌리게 해줘” is enough to begin. The user supplies the goal. You own the implementation, including data preparation, simulator integration, the evaluator, baselines, new candidates, tests and delivery. Never require the user to write Python or run CLI commands. Inspect what is available and ask only for missing inputs or access that block execution.

Distinguish finding an original solution from reproducing a published one. For a fresh search, derive hypotheses from the problem and development failures. Avoid published policies, weights and test results. For explanations or reproduction requests, see [the illustrated examples](references/protocol.md), which disclose published solutions. Do not treat them as mandatory designs or results of this project.

## Run the two built-in experiments

When the user asks to find, train, try or evaluate a solver for MNIST or the simulated pen-catching hand, run the matching recipe end to end. Use the general procedure below for other problems. If both are requested, run both. For an explanation alone, do not start a run.

1. Check the problem and constraints. The digit search tries small quantized classifiers, targeting ≥95% on both original and right-shifted digits. For pen spinning, run fresh evolution using only the verified physical scene. Never load reference code, precomputed poses, cached candidates, old experiment logs or hand-authored starting trajectories. Disclose the periodic motion prior, simulation-only evaluation and any prior exposure to reference solutions. Never substitute a published controller when search fails. If a target, data source or budget differs, adapt the task and selection criteria before running.
2. Work from the repository root. On Linux use Python 3.12 and a local virtual environment. Check Bubblewrap first. Install only the requested extra. Choose a fresh output directory for each run. In a project with Heuristic already installed, use that installation with the appropriate extras.
3. Run the matching commands yourself. The CLI fetches and verifies assets, evaluates candidates, freezes one, validates it once and exports on success. Allow several minutes on CPU. Do not run a second validation or silently switch to synthetic examples.

```sh
# Create the environment once if needed.
python3.12 -m venv .venv

# MNIST
.venv/bin/python -m pip install -e '.[mnist]'
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m heuristic discover mnist runs/mnist

# Robot hand
.venv/bin/python -m pip install -e '.[pen]'
.venv/bin/python -m heuristic discover pen runs/hand --generations 48 --drops 12
```

4. Inspect `report.json`, `trials.jsonl`, `validation.json` and, on success, `export/solver.py` and `export/manifest.json`. Report measured baseline and candidate results by group, denominators, code size, search scope and limitations. Count each digit and its shifted version as paired observations. The public benchmark and the fixed reserved set are reused across runs. Hand results concern simulation only. Report contacts, retention, winding and full successes separately for each thickness, mass, friction and camera condition. Include the count of short training simulations. A high short-horizon reward is insufficient for success. If the frozen policy failed, report the failed result, never deliver a development candidate as a validated solver.
5. Deliver the actual solver and evidence. If the command failed, diagnose it from the logs. Keep failed attempts and do not present them as passing. See [the recipe details](references/recipes.md) for inputs, thresholds and constraints.

## 1. Define the experiment

- Unless the task requires fresh discovery, look for a compatible existing solver, its scope and failure evidence. Re-evaluate it on this task before reusing it.
- Specify the deployment input, forbidden information, output, units, hard constraints, objective, baseline, expected reuse count and search budget. Identify distribution shifts that would make a success meaningful. If success cannot be measured yet, design a test first.
- Read [the internal runner contract](references/runner.md). Check which data, runtime and simulator dependencies are available. For classification, keep training and scoring separate. For simulation, let the trusted evaluator execute a compact plan returned by the candidate and observe its trajectory. If the current runner cannot express the problem, build an appropriate isolated adapter or explain the exact blocker. Create a new task directory with a reviewed, self-contained `task.py` and a simple `baseline.py`. The evaluator runs on the host. Never run an unreviewed task or import a proposed solver on the host.
- Precommit loss thresholds and group tests. Reserve unseen inputs. Keep existing test data, secrets, target values and simulation internals out of the candidate inputs. Disclose if the rule or benchmark is public.
- Check Linux, `bwrap`, `prlimit` and `/usr/bin/python3`. Use `python3 -m heuristic` in the repo or installed `heuristic`. If isolation fails, report the missing dependency. Do not fall back to unrestricted evaluation.

## 2. Search on development data

Use a fresh run directory. Replace uppercase placeholders. The baseline consumes slot 0.

```sh
python3 -m heuristic init TASK RUN --budget 20 --timeout 5 --memory-mb 256
python3 -m heuristic try RUN SOURCE.py --parent 0 --hypothesis "mechanism and expected change"
python3 -m heuristic list RUN
```

- Fix evaluator defects in a new run. Never silently change a running task, ledger, threshold or split.
- Generate competing structures, including a simple traditional algorithm. Inspect the largest development losses by case index. Distinguish specification errors, runtime failures, weak representation and overfitting.
- Change structure and tune constants in separate trials. Record the parent and mechanism. Use a small grid or an external optimizer when helpful. Evaluate every claimed candidate through the same harness. Keep a separate tally of agent time, tokens and external search costs if available.
- Stop at the agreed budget, target or diminishing returns. Compare mean loss, worst group, bytes and batch time. Avoid choosing on tiny timing differences. Prefer a simple feasible solution. If no candidate is credible, report the negative result and leave the holdout unused.

## 3. Freeze once and deliver

Review the chosen code for batch leakage, hidden state, unsafe behavior, dependence on the evaluator and unexplained constants. Confirm constraints. Choose ID from development evidence only.

```sh
python3 -m heuristic freeze RUN ID
python3 -m heuristic validate RUN
python3 -m heuristic export RUN DEST
```

- A failed or interrupted validation consumes the attempt. Do not remove the attempt marker. For another research round, use fresh independent conditions, document previous exposure and start a new run.
- Only export a passing candidate. Inspect code before any deployment outside isolation. Explain how to call `solve(x)` without an LLM, and when to fall back to the baseline.
- Report the task and comparator, hypothesis changes, development and holdout denominators, paired differences, worst groups, failures, budget used, dependencies, scope, and revalidation triggers. Separate per-batch timing from deployment latency. Include paths to artifacts and remaining uncertainty. Do not present a hand-authored demo as autonomous discovery.
