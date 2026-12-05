- [An Integrated Repair Agent for Ianvs Benchmarking Jobs](#an-integrated-repair-agent-for-ianvs-benchmarking-jobs)
  - [Motivation](#motivation)
    - [Goals](#goals)
  - [Proposal](#proposal)
    - [Use Cases](#use-cases)
  - [Design Details](#design-details)
    - [Implementation Detail](#implementation-detail)
      - [Change of Ianvs](#change-of-ianvs)
      - [Change of Sedna](#change-of-sedna)
      - [Example Implementation](#example-implementation)
    - [Benchmark Construction](#benchmark-construction)
      - [Construction Method](#construction-method)
      - [Metric Selection](#metric-selection)
    - [Repair Agent Background](#repair-agent-background)
      - [Job and Run Attempt](#job-and-run-attempt)
      - [Run Attempt Records](#run-attempt-records)
      - [Checks in the Target Environment](#checks-in-the-target-environment)
    - [Repair Strategies](#repair-strategies)
      - [Host Repair Strategy](#host-repair-strategy)
        - [Run Evidence](#run-evidence)
        - [Repair Approval](#repair-approval)
        - [Evaluation Metrics](#evaluation-metrics)
        - [Resuming a Session (Optional)](#resuming-a-session-optional)
      - [Sandboxed Repair Strategy](#sandboxed-repair-strategy)
    - [Summary](#summary)
  - [Roadmap](#roadmap)
    - [Phase 1 (Weeks 1-3)](#phase-1-weeks-1-3)
    - [Phase 2 (Weeks 4-6)](#phase-2-weeks-4-6)
    - [Phase 3 (Weeks 7-12)](#phase-3-weeks-7-12)
  - [References](#references)

# An Integrated Repair Agent for Ianvs Benchmarking Jobs
## Motivation

A user starts the Simple QA example with `ianvs -f examples/llm_simple_qa/benchmarkingjob.yaml`. Ianvs reaches the configured `gen` module and reports `No module named 'transformers'`. The run ends before it can score an answer. Installing the wheel restores the import, but the user still needs to determine whether the original model can answer the original question and produce the required metric.

Ianvs already builds test cases, runs algorithms and computes metrics. A repair session can use this same evaluation path to answer three questions.

1. Which operation failed, in which interpreter and working copy?
2. What change did the user authorize, and which environment or file did it affect?
3. Did a new launch complete the intended cases and produce their required metrics?

### Goals

* Task 1: Record each launch of an existing Benchmarking Job and make its evidence retrievable.
* Task 2: Diagnose dependency, configuration and example-source failures, obtain approval for the proposed change and verify it with the original job.
* Advanced Task: Run selected attempts in the Simulation Sandbox and link their case outputs to the repair report.

Highlight: A single built-in repair agent will use the ordinary Ianvs command, case controller and reporting modules.

## Proposal

We propose a repair mode for the Ianvs CLI. The user opens a terminal interface for a job, reviews a command or file diff, approves a specific change and requests a rerun. Each launch has its own Run Attempt. The Story Manager records the initial failure, the intervening repair and the verification evidence.

### Use Cases

* An example user can restore a missing dependency in the interpreter that reported it. A contributor can fix a YAML path or an example method in a session working copy. A benchmark author can reopen the session and cite the attempts behind a Test Report.

## Design Details

The architecture below uses the three modules of the existing Ianvs benchmark node [1].

- In *Test Environment Manager*, the job supplies the dataset and metrics. Agent Configuration selects the repair model, system prompt and check templates and creates one `ModelClient` for the session.
- In *Test Case Controller*, `AgentController` chooses the next check or repair. `ToolExecutor` validates the operation and its arguments. `Runner` launches and observes the ordinary evaluation process.
- In *Story Manager*, `SessionStore` retains session events and attempt evidence. `Rank` continues to produce the algorithm's results.

<img src="./figures/ianvs-architecture-proposal.png" alt="The three existing Ianvs managers and the proposed additions for agent configuration, execution and storage" style="zoom:33%;" />

### Implementation Detail

#### Change of Ianvs

The existing `core/cmd/benchmarking.py` parser will handle the three invocations below. The first is the ordinary command. The second opens the proposed repair interface with an agent configuration. The third reopens a recorded session.

```bash
ianvs -f examples/llm_simple_qa/benchmarkingjob.yaml
ianvs --agent -f examples/llm_simple_qa/benchmarkingjob.yaml --agent-config ./agent.yaml
ianvs --agent --resume SESSION_ID
```

**Proposed file layout.** The figure groups the files under their existing directories in `core/`. The proposal extends two files, adds eight and calls three existing files through their current interfaces.

![Proposed core file layout grouped by CLI, Test Environment Manager, Test Case Controller and Story Manager, with each file marked Add, Extend or Reuse](./figures/repair-file-layout.png)

| File under `core/` | Change | How it participates in a repair |
| --- | --- | --- |
| `cmd/benchmarking.py` | Extend | Keep the ordinary `-f` route. On `--agent`, handle `--resume` before requiring a job file and load the optional terminal and model dependencies only in repair mode. |
| `cmd/obj/benchmarkingjob.py` | Extend | Add an optional observer to `BenchmarkingJob.run(on_result=None)`. Report the case plan after construction, the results from this run and completion after ranking and cleanup. Ordinary callers still call `run()`. |
| `cmd/agent_tui.py` | Add | Show the failure, the target interpreter or file, and the proposed command or diff. Pass the user's decision to the controller, then display the rerun result. |
| `testenvmanager/testenv/testenv.py` | Reuse | The job calls `TestEnv.prepare()` to prepare the dataset declared by the benchmark. |
| `testenvmanager/agent_config.py` | Add | `load_agent_config(path) -> AgentConfiguration` reads the repair model settings, prompt and check-template paths, and target Python. At session startup, `config.create_model_client() -> ModelClient` creates the shared client. |
| `testenvmanager/model_client.py` | Add | Implement the client used by the controller. Send the selected check template and relevant evidence to the repair model and return its text or proposed tool call. |
| `testcasecontroller/testcasecontroller.py` | Reuse | The job calls `build_testcases(test_env, test_object)` to populate `test_cases`. On the host, `run_testcases(workspace)` returns the successful cases and a mapping from case ID to metrics and time. |
| `testcasecontroller/agent_controller.py` | Add | Use the session context and model client to select a check. Request approval for a change, dispatch the approved operation to the executor and ask the runner to verify it. |
| `testcasecontroller/session_context.py` | Add | Supply the controller, executor and runner with the same job ID, session ID, interpreter, working copy and authorized paths. |
| `testcasecontroller/tool_executor.py` | Add | `ToolExecutor.execute(context, request) -> ToolResult` checks the target and arguments. For a source edit, verify the approved file version and diff before applying it in the session copy. |
| `testcasecontroller/runner.py` | Add | `Runner.run(context, attempt_id) -> AttemptResult` launches the ordinary CLI with the target Python and collects that attempt's logs, exit status and case results. |
| `storymanager/rank/rank.py` | Reuse | The job passes its successful cases and results to `Rank.save(test_cases, test_results, output_dir)`, then calls `Rank.plot()` for the configured plots. |
| `storymanager/session_store.py` | Add | Allocate record IDs and save each attempt's result and the intervening repair events. Reports call `get_attempt(session_id, attempt_id) -> AttemptResult` to retrieve that run's evidence. |

For the [example source fix](#example-implementation), the controller presents the one-line diff in the terminal. After approval, the executor applies it to the session copy. The runner starts the same job with attempt-specific report and output paths (`--internal-report PATH` and `--internal-workspace PATH`). The child sets its workspace in memory. The session store retains the failed result, the edit event and the rerun result so the report can cite each one.

In the child process, the job passes the case IDs to the observer as soon as the existing controller has built the plan.

```python
self.testcase_controller.build_testcases(self.test_env, self.test_object)
if on_result is not None:
    planned = [str(case.id) for case in self.testcase_controller.test_cases]
    on_result("cases_built", {"planned_case_ids": planned})
```

#### Change of Sedna

This proposal requires no changes to Sedna. The repair agent runs in Ianvs, and each example continues to use its existing Sedna interfaces when the agent reruns the benchmark.

#### Example Implementation

The proposed `agent.yaml` selects the repair model and the interpreter that will run the benchmark. Resolve the prompt, static and dynamic check templates and interpreter relative to this file. Keep the resolved interpreter in `SessionContext` across resumes. The client resolves the named credential locally and excludes its value from prompts, tool logs and reports.

```yaml
model:
  endpoint: https://model.example.org/v1
  name: repair-model
  api_key_env: IANVS_REPAIR_MODEL_KEY
system_prompt: ./prompts/repair.md
check_templates:
  static: ./checks/static.md
  dynamic: ./checks/dynamic.md
target:
  python: ./.venv/bin/python
```

In this manual WSL example, Ianvs runs Simple QA with `Qwen2.5-0.5B-Instruct` on one multiple-choice question [2], [3]. The terminal uses the same active Python environment and working directory throughout.

**1. Run the benchmark and inspect the failure.** The first launch exits with code 1. Its log reports `No module named 'transformers'`. The model never answers the question, so this attempt produces no accuracy score.

```bash
job=examples/llm_simple_qa/benchmarkingjob.yaml
python -m core.cmd.benchmarking -f "$job" > first.log 2>&1
```

**2. Install the missing package.** Use the same Python interpreter to install `transformers` from the local wheel directory. This installation is the repair operation between the two attempts.

```bash
python -m pip install --no-index --find-links ../wheels --no-deps transformers==5.17.0
```

**3. Rerun the same benchmark.** Keep the job, model and question fixed. Write this attempt's output to a separate log so both runs can be inspected.

```bash
python -m core.cmd.benchmarking -f "$job" > rerun.log 2>&1
```

![WSL terminal showing the missing package, its installation, and a successful rerun with an accuracy of 1.0](./figures/ianvs-simple-qa-wsl.png)

The screenshot shows the manual reproduction on 3 December 2026. The rerun exits with code 0. Below `BaseModel predict`, the first `['A']` is the reference answer and the second is the model's answer. The last command reads `acc` from the new `selected_rank.csv`. One correct answer out of one question gives `1.0`. The proposed agent would carry out these steps with the user's approval for the installation.

For the proposed source-repair test, compare the call in the session copy with the original Simple QA source [3].

![Simple QA source showing predict calling self._infer on line 65 and the method definition on line 75](./figures/simple-qa-source-call.png)

In the original file, line 65 calls `self._infer(line)` and line 75 defines `_infer`. In the proposed test, change the call to `_infre` in the working copy. The agent would show the one-line repair below for approval before applying it and rerunning the job.

```diff
-            response = self._infre(line)
+            response = self._infer(line)
```

### Benchmark Construction

#### Construction Method

Create a session working copy with the repository's relative paths and the registered locations of external data and models. Record the selected algorithm, model, parameters, input versions, labels, metrics and thresholds. Test dependency installation, a broken YAML path and a broken example method independently. In each case, run the same logical job again against the protected inputs.

The controller reserves an attempt ID before every launch, including a process that fails to start. The Runner keeps stdout, stderr, the process status and the most recent observed stage. The child records `cases_built` after construction and `run_completed` only after ranking and normal cleanup. If an import fails early, unavailable case counts and metrics remain unknown.

#### Metric Selection

Record the rerun as complete only when both checks pass.

- **Did the evaluation process finish normally?** Check that it exited with code 0 and wrote its `run_completed` record after ranking and cleanup.
- **Did every planned test case produce its results?** Check that the rerun's plan matches the original job and contains at least one case. For each planned case, find a successful result from this attempt with a valid value for every metric the job requires.

For example, suppose the job calls for two cases, one for model A and one for model B. If the process finishes normally but this attempt contains only A's result, record partial completion. B's result is unverified. Match results to the plan by case ID within the attempt. Across launches, match cases by algorithm, modules and parameters because the CLI assigns fresh IDs. Use only the current attempt's results because `Rank` can include scores from earlier runs.

Report the measured scores. If the job specifies a threshold, also report whether the score meets it. Simple QA specified accuracy without a minimum. The model answered the one question correctly, so this run recorded `acc = 1.0`. An incorrect answer would still give a valid score of `0.0` for a completed run.

### Repair Agent Background

#### Job and Run Attempt

The object diagram places Test Case and Run Attempt at the same level. A Test Case evaluates a Test Object in one Test Environment. Each Run Attempt is one launch of the logical Benchmarking Job. A launch can execute several cases or stop before building any.

<img src="./figures/ianvs-run-attempt-object-model.png" alt="Approved Ianvs object model with the Job to Run Attempt association and the owners of the result" style="zoom:33%;" />

Each successful parse of the job YAML creates a new Python `BenchmarkingJob` instance. The logical job ID persists across launches. Installing a dependency is an event that refers to the failure which prompted it.

#### Run Attempt Records

The enlarged view shows the original relationship endpoints and the stored result. **New task** creates a job ID for the intended evaluation. **New session** retains the selected job ID and assigns a session ID. Using the same YAML path alone does not establish job identity.

<img src="./figures/ianvs-object-reading-detail.png" alt="Original Job and Run Attempt endpoint labels 1 and n and the Story Manager's stored AttemptResult" style="zoom:33%;" />

`SessionStore` indexes events by session and attempts by job. It keeps the first failure after a later attempt succeeds. A Test Report can cite a failure by attempt ID, an installation or edit by event ID and the new score by its own attempt ID.

#### Checks in the Target Environment

The enlarged module groups show the configured client and the controller that uses it. The two `ModelClient` labels represent one object. `SessionContext` stores the job, session, interpreter, working directory and authorized scope. `AgentController` selects the relevant check template and evidence, and the client returns text or a tool name and arguments.

<img src="./figures/ianvs-controller-reading-detail.png" alt="Agent Configuration, the shared ModelClient, ToolExecutor and SessionContext in the approved module and object groups" style="zoom:30%;" />

For CI reuse, start a validator subprocess in the session's working copy using the target interpreter. The inventory supplies the example directory, Python version and declared setup steps [4].

![Lines 181–188 of the example inventory showing the curb-detection entry, with its benchmark_file highlighted on line 187](./figures/curb-detection-inventory.png)

The screenshot shows the start of the [curb-detection inventory entry used for the check](https://github.com/kubeedge/ianvs/blob/844d19c286753f0e81098ef1d474247bd171f4d6/.github/workflows/validator/data/example_inventory.yaml#L181-L211). Line 181 starts the record for `rfnet_lifelong_learning`. On line 187, `benchmark_file` gives the same repository-relative path as `job_file` in the code below. That match selects the entire record as `entry`, including the Python version on line 184 and the preparation steps further down in the file. The validator uses this record to check the example in the current working copy.

```python
from pathlib import Path
import sys

root = Path.cwd()
validator = root / ".github/workflows/validator"
sys.path.insert(0, str(validator))
from services.inventory_loader import load_inventory_examples
from static_validator import validate_example

entries = load_inventory_examples(validator / "data/example_inventory.yaml", active_only=False)
job_file = "examples/cityscapes-synthia/lifelong_learning_bench/curb-detection/benchmarkingjob.yaml"
entry = next((item for item in entries if item.get("benchmark_file") == job_file), None)
if entry is None:
    print("No inventory entry for this job. Continue from its job YAML.")
else:
    report = validate_example(repo_root=root, example=entry)
    for check in report.checks:
        if check.name == "Repository path references exist":
            print(check.status, len(check.details))
```

`load_inventory_examples(inventory_path, active_only=False)` returns a list of entry dictionaries. `validate_example(repo_root, example)` returns an `ExampleReport` whose checks have a name, status, message and details. When the validator directory or inventory entry is unavailable, use the job YAML and record the unavailable check. The static comparison below covers one named check on the two revisions of the curb-detection restoration [5].

![WSL terminal rerunning the same repository path check before and after the curb-detection restoration](./figures/curb-path-check-terminal.png)

In the first run, `ERROR 7` means the check found seven broken references. For example, line 16 of `testenv/testenv.yaml` pointed to an `accuracy.py` file that the validator could not find at that path. The second run checks the restored revision. `PASS 0` means this check found zero broken references. Other checks retained warnings.

For active entries, the existing dynamic validators also accept a checkout root and a list of entries and return a `StaticValidationReport`. Read the first entry's outcomes in `report.reports[0].checks` [6].

![CI runner source showing the switches for dependency checks, environment preparation, JSONL validation and smoke tests](./figures/ci-dynamic-validation-calls.png)

The screenshot shows four excerpts from `validation_runner.py` [6]. Lines 214, 223 and 238 check the requested option and the list of eligible examples before invoking the dependency check, environment preparation or smoke workload. Line 230 handles JSONL validation through its own option. The agent can reuse the following three calls as needed.

- `dependency_validator.validate_examples(root, [entry], install_mode="skip")` checks dependency declarations and relevant Sedna interfaces. The installation mode requires approval for the exact change.
- `smoke_test_validator.prepare_example_environments(root, [entry])` invokes the declared preparation scripts and arguments after approval. Record inactive entries as skipped when following CI policy.
- `smoke_test_validator.validate_examples(root, [entry])` runs the smoke workload. Simple QA smoke uses a preset response. Verification of the user's repair launches the specified model.

### Repair Strategies

Choose the execution target that contains the failure. Host repairs use the recorded interpreter and session copy. Sandboxed repairs carry an approved change into the image or inputs used for the next isolated attempt.

#### Host Repair Strategy

In the manual Simple QA experiment, the first run failed because `transformers` was missing. We installed the dependency and ran the same job again. The figure labels the two runs with A (Attempt) and the installation with E (Event). Its IDs are illustrative.

<img src="./figures/simple-qa-repair-sequence.png" alt="Two launches of one Simple QA job with a dependency installation between them" style="zoom: 33%;" />

##### Run Evidence

On 19 November 2026, we ran the Simple QA job twice by hand in WSL with Ianvs `b9cf9e6` and Python 3.12. Both runs used the same command, working directory and one-question dataset prepared with `--smoke`. On the rerun, `Qwen/Qwen2.5-0.5B-Instruct` answered the question.

**Record IDs.** The letter identifies the type of record. **A** (Attempt) marks one benchmark launch. **E** (Event) marks an action recorded during a session, such as installing a dependency. **S** (Session) identifies one repair session. **J** (Job) identifies the benchmarking job across its runs. The table and diagram use illustrative IDs for the same job and session.

| Record ID | Operation | Observed evidence |
| --- | --- | --- |
| `A01` | Launch the job for the first time. | Importing `transformers` failed. Exit 1, no `acc`. |
| `E01` | Install the local `transformers==5.17.0` wheel with the same interpreter. | pip exited 0. This installation addresses the missing dependency reported in `A01`. |
| `A02` | Run the same command again. | Exit 0. The model selected option A, matching the reference answer. The new CSV recorded `acc = 1.0` for one question in one test case. |

![Proposed lookup of the two attempts for job J01 and the installation event for session S01](./figures/session-evidence-lookup.png)

In the proposed lookup, selecting job `J01` returns both launches. Within session `S01`, the installation event `E01` points back to the failed attempt `A01`, while the result for `A02` supplies the new score. A Test Report can cite all three records so readers can trace the failure, the change and its verification. The comments below show the expected values for this example.

```python
attempts = store.list_attempts(job_id="J01")
repair = store.get_event(session_id="S01", event_id="E01")
result = store.get_attempt(session_id="S01", attempt_id="A02")
print([item.attempt_id for item in attempts])  # ['A01', 'A02']
print(repair.attempt_id, result.exit_code)    # A01 0
```

##### Repair Approval

For the installation marked `E01` above, the proposed TUI would show the target Python interpreter and the command that installs `transformers==5.17.0`. The user approves that specific operation. For the [one-line source fix](#example-implementation), the user would instead review the file path, version and diff. Before writing, `ToolExecutor` checks that the approved target still matches. If the file changed, it requests a fresh review. The original checkout, dataset, model, labels and metric remain protected. Applying the verified patch to another checkout requires a separate decision. Users may also make the change themselves and request a rerun.

##### Evaluation Metrics

<img src="./figures/repair-attempt-verification.png" alt="The verification outcome depends on which planned cases and metrics the attempt actually returned" style="zoom: 33%;" />

Read the middle branch for a job that expects cases A and B. If the process exits with code 0 and only A returns a result, `Runner` records partial completion. For a complete run, the process must finish normally, the recorded plan must match the nonempty plan for the job and every planned case must succeed with valid metrics. Check any declared thresholds separately. In the Simple QA run above, the measured `acc = 1.0` applies to the single question tested. The job specified no minimum score.

##### Resuming a Session (Optional)

<img src="./figures/repair-cli-routes.png" alt="The CLI opens a saved repair session by its session ID" style="zoom: 33%;" />

The bottom route illustrates what happens if the user pauses after installing the dependency in session `S01`. With the proposed command `ianvs --agent --resume S01`, the controller retrieves the recorded job, interpreter and working copy and checks the process and any unfinished change. Reopening the session adds no attempt. Launching the benchmark again creates the next attempt.

#### Sandboxed Repair Strategy

Enable the job’s `simulation` and `sandbox_profile` when starting a selected Run Attempt. The host and the pods have distinct responsibilities.

<img src="./figures/repair-sandbox-execution.png" alt="The host prepares the job and collects results from a Kubernetes Job for each case" style="zoom:50%;" />

For an isolated attempt, the host starts one simulation cluster and prepares the cases and image. Each case runs in a separate Kubernetes Job. The host collects available `sandbox.log`, `sandbox_result.json` and metrics under the attempt. An approved container dependency must reach the next image. Record the cluster identity, resolved image and collected output paths. A fault in the host interpreter requires a host rerun. [7], [8]

If cluster setup fails before a case starts, retain the host log, record unobserved results as unknown and check for remaining resources before retrying. For curb detection, the contributor reported a sandbox trial using 4% of the real dataset [7]. The CI smoke run for PR #1026 used a separately generated dataset [5].

![Curb-detection CI artifact showing the 16 training samples, four test samples and two training rounds](./figures/curb-detection-ci-smoke.png)

Line 190 of the CI report records 16 training samples and four test samples. Line 203 shows how the 16 training samples were divided over two rounds, eight per round. These counts describe the CI run. The contributor's 4% figure describes the separate sandbox trial.

![Independent scenario result EXP-029 showing successful identity, correctness and service-level checks](./figures/scenario-verifier-result.png)

The [published result for trial `EXP-029`](https://github.com/bugkeep/ianvs/blob/e0e6297f03bef6e669dace854703dce2a0a44d2c/docs/proposals/test-reports/cloud-edge-ai-infra-repair/reference/results.json#L3-L19) illustrates the verdict a service verifier can supply [9]. Line 11 records the root-cause assessment. Lines 15–19 separately record the outcome of the identity, correctness and service-level checks. In the proposed integration, the scenario runner calls `store.attach_verifier_result(session_id, attempt_id, trial_id, verdict, evidence_refs) -> SessionEvent` with the verdict and its evidence. The store checks the registered trial-to-attempt association and returns the event. The Test Report can cite the verifier's verdict alongside the agent's diagnosis.

### Summary

Task 1 will establish the command entry and run records.

- Demonstrate ordinary evaluation, then retrieve a repair session’s first failure, approved change and rerun by ID.

Task 2 will verify dependency, configuration and source repairs.

- Rerun each repair with the original model, data, labels and metric.
- Reject unapproved, stale or out-of-scope writes and detect manually altered labels or scoring code.
- Check that a missing case, stale ranking CSV or missing completion record prevents a successful verdict.

The advanced task will verify isolated execution and reporting.

- Run two sandboxed attempts and identify the image and case outputs that verify the approved change.
- Retain setup-failure evidence and report the independent scenario verdict alongside the agent’s diagnosis.

## Roadmap

### Phase 1 (Weeks 1-3)

- Add the CLI entry, case-plan observer and session store.
- Demonstrate an ordinary run and two instrumented launches with separate reports.

### Phase 2 (Weeks 4-6)

- Connect the model, terminal interface, working copy and CI checks.
- Demonstrate dependency, YAML and source repairs with approvals, refusal tests and verified reruns.

### Phase 3 (Weeks 7-12)

- Integrate the Simulation Sandbox, session resume and independent scenario-verifier evidence.
- Review the two isolated attempts, a host-side setup failure and a report reopened by session ID.

## References

[1] KubeEdge-Ianvs, [Architecture and definitions of objects](https://ianvs.readthedocs.io/en/latest/distributed-synergy-ai-benchmarking.html).

[2] KubeEdge-Ianvs, [Simple QA example and job configuration at the tested revision](https://github.com/kubeedge/ianvs/tree/b9cf9e6814b3233169a40ac24abae5a04070b395/examples/llm_simple_qa).

[3] KubeEdge-Ianvs, [Simple QA model implementation at the tested revision](https://github.com/kubeedge/ianvs/blob/b9cf9e6814b3233169a40ac24abae5a04070b395/examples/llm_simple_qa/testalgorithms/gen/basemodel.py#L61-L76).

[4] KubeEdge-Ianvs, [Example inventory loader](https://github.com/kubeedge/ianvs/blob/844d19c286753f0e81098ef1d474247bd171f4d6/.github/workflows/validator/services/inventory_loader.py#L165-L167).

[5] KubeEdge-Ianvs, [Curb-detection example restoration, PR #1026](https://github.com/kubeedge/ianvs/pull/1026), and [CI smoke run](https://github.com/kubeedge/ianvs/actions/runs/44492266425/job/135450743184).

[6] KubeEdge-Ianvs, [Example validation runner and dynamic check sequence](https://github.com/kubeedge/ianvs/blob/c4c3a9fdf1cac711e953af4f9ac13c75e3666628/.github/workflows/validator/validation_runner.py#L197-L244).

[7] KubeEdge-Ianvs, [Simulation Sandbox implementation, PR #1041](https://github.com/kubeedge/ianvs/pull/1041), and [the contributor’s curb-detection sandbox run](https://github.com/kubeedge/ianvs/issues/348#issuecomment-5646272094).

[8] KubeEdge-Ianvs, [Simulation environment and sandbox configuration](https://github.com/kubeedge/ianvs/blob/c4c3a9fdf1cac711e953af4f9ac13c75e3666628/docs/guides/how-to-build-simulation-env.md#L129-L168).

[9] KubeEdge-Ianvs, [Cloud-edge infrastructure repair scenario, draft implementation PR #1010](https://github.com/kubeedge/ianvs/pull/1010).
