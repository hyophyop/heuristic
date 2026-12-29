---
name: solver-discovery
description: Discover, compare and validate reusable Python solvers for measurable repeated tasks. Use for heuristic learning, symbolic formula search, algorithm or policy discovery, or requests to find a low-cost executable alternative to repeated inference. 반복 실행할 수식·휴리스틱·제어 정책·알고리즘을 실험으로 탐색하고 검증할 때 사용한다.
---

# Solver Discovery

Deliver a small executable solver and evidence of when it works. Use the user's language. Never claim an experimental result without running it.

## 1. Define the experiment

- Look for a compatible existing solver, its scope and failure evidence. Re-evaluate it on this task before reusing it.
- Specify the deployment input, forbidden information, output, units, hard constraints, objective, baseline, expected reuse count and search budget. Identify distribution shifts that would make a success meaningful. If success cannot be measured yet, design a test first.
- Read [the task contract and search guide](references/protocol.md). Start from the nearest example in the repository. Create a new task directory with a reviewed, self-contained `task.py` and a simple `baseline.py`. The evaluator runs on the host. Never run an unreviewed task or import a proposed solver on the host.
- Precommit loss thresholds and group tests. Reserve unseen inputs. Keep existing test data, secrets, target values and simulation internals out of the candidate inputs. Disclose if the rule or benchmark is public.
- Check Linux, `bwrap`, `prlimit` and `/usr/bin/python3`. Use `python3 -m solver_discovery` in the repo or installed `solver-discovery`. If isolation fails, report the missing dependency. Do not fall back to unrestricted evaluation.

## 2. Search on development data

Use a fresh run directory. Replace uppercase placeholders. The baseline consumes slot 0.

```sh
python3 -m solver_discovery init TASK RUN --budget 20 --timeout 5 --memory-mb 256
python3 -m solver_discovery try RUN SOURCE.py --parent 0 --hypothesis "mechanism and expected change"
python3 -m solver_discovery list RUN
```

- Fix evaluator defects in a new run. Never silently change a running task, ledger, threshold or split.
- Generate competing structures, including a simple traditional algorithm. Inspect the largest development losses by case index. Distinguish specification errors, runtime failures, weak representation and overfitting.
- Change structure and tune constants in separate trials. Record the parent and mechanism. Use a small grid or an external optimizer when helpful. Evaluate every claimed candidate through the same harness. Keep a separate tally of agent time, tokens and external search costs if available.
- Stop at the agreed budget, target or diminishing returns. Compare mean loss, worst group, bytes and batch time. Avoid choosing on tiny timing differences. Prefer a simple feasible solution. If no candidate is credible, report the negative result and leave the holdout unused.

## 3. Freeze once and deliver

Review the chosen code for batch leakage, hidden state, unsafe behavior, dependence on the evaluator and unexplained constants. Confirm constraints. Choose ID from development evidence only.

```sh
python3 -m solver_discovery freeze RUN ID
python3 -m solver_discovery validate RUN
python3 -m solver_discovery export RUN DEST
```

- A failed or interrupted validation consumes the attempt. Do not remove the attempt marker. For another research round, use fresh independent conditions, document previous exposure and start a new run.
- Only export a passing candidate. Inspect code before any deployment outside isolation. Explain how to call `solve(x)` without an LLM, and when to fall back to the baseline.
- Report the task and comparator, hypothesis changes, development and holdout denominators, paired differences, worst groups, failures, budget used, dependencies, scope, and revalidation triggers. Separate per-batch timing from deployment latency. Include paths to artifacts and remaining uncertainty. Do not present a hand-authored demo as autonomous discovery.
