- [An Integrated Repair Agent for Ianvs Benchmarking Jobs](#an-integrated-repair-agent-for-ianvs-benchmarking-jobs)
  - [Motivation](#motivation)
    - [Goals](#goals)
  - [Proposal](#proposal)
    - [Use Cases](#use-cases)
    - [Using the Repair Agent](#using-the-repair-agent)
  - [Design Details](#design-details)
    - [Class Relationships](#class-relationships)
      - [Session Context](#session-context)
      - [AgentLoop and ParadigmBase](#agentloop-and-paradigmbase)
      - [Story Manager](#story-manager)
    - [Implementation Detail](#implementation-detail)
      - [Change of Ianvs](#change-of-ianvs)
      - [Scheduling Repair Steps](#scheduling-repair-steps)
      - [Resuming a Session (Optional)](#resuming-a-session-optional)
      - [Tools and CI](#tools-and-ci)
      - [Change of Sedna](#change-of-sedna)
      - [Example Implementation](#example-implementation)
        - [Agent Configuration](#agent-configuration)
        - [Agent Module Loading](#agent-module-loading)
        - [Agent Strategies](#agent-strategies)
    - [Benchmark Construction](#benchmark-construction)
      - [Construction Method](#construction-method)
      - [Metric Selection](#metric-selection)
      - [Verifying a Repair](#verifying-a-repair)
    - [Repair Strategies](#repair-strategies)
      - [Host Repair Strategy](#host-repair-strategy)
      - [Sandboxed Repair Strategy](#sandboxed-repair-strategy)
    - [Acceptance Checks](#acceptance-checks)
  - [Roadmap](#roadmap)
    - [Phase 1 (Weeks 1-3)](#phase-1-weeks-1-3)
    - [Phase 2 (Weeks 4-6)](#phase-2-weeks-4-6)
    - [Phase 3 (Weeks 7-12)](#phase-3-weeks-7-12)
  - [References](#references)

# An Integrated Repair Agent for Ianvs Benchmarking Jobs

## Motivation

A user starts the Simple QA example with `ianvs -f examples/llm_simple_qa/benchmarkingjob.yaml`. Ianvs reaches the configured `gen` module and reports `No module named 'transformers'`. The run ends before it can score an answer. Installing the wheel restores the import, but the user still needs to determine whether the original model can answer the original question and produce the required metric.

The user needs to find the Python environment that failed, decide whether to change it and check the result. Even a broken job file should be enough to start that conversation. A repair session should answer three questions.

1. Which operation failed, in which interpreter and working copy?
2. What change did the user authorize, and which environment or file did it affect?
3. Did a new launch complete the intended cases and produce their required metrics?

We propose a repair agent in `examples/ianvs_repair_agent/` and a reusable `AgentLoop` paradigm in `core/`. The example decides which evidence to collect and which repair to propose. Ianvs executes one step per `TestCase`, records the result and makes the observation available to the next decision. A fresh run of the user's job supplies the evidence that the repair worked.

### Goals

* **Task 1. Diagnose a user's job.** Start the reference agent even when the target cannot load its YAML, dataset or Python module. Identify the failing operation in the actual host or Simulation Sandbox environment and show the evidence.
* **Task 2. Make and verify an approved repair.** Present an exact command or diff, apply the user's decision, rerun the intended workload and explain what changed. If a different error appears, continue from that evidence. Save the steps and both outcomes in a Local Test Report.

* **Task 3. Evaluate a repair strategy.** Give two implementations the same observation and permissions. Check which action each one requests, whether that action is justified, and how much time and model usage the decision costs.

## Proposal

### Use Cases

**1. Use the agent to diagnose and repair an Ianvs example.** A contributor starts with a failing job. The agent locates the failure in the actual interpreter or working copy, shows a proposed command or patch and asks for permission. The user can stop with a diagnosis or authorize a change. A fresh run then shows whether the original example works and which issue, if any, remains. The user receives the evidence, the approved change and a Local Test Report.

**2. Use Ianvs to evaluate different agent implementations.** A developer selects [ReAct or Plan-and-Execute](#agent-strategies) in `agent.yaml`. Each runs in its own session from the same initial fault. Ianvs treats one decision and its observation as one test case. A reviewer can see whether each strategy checked the right Python interpreter, whether it requested approval before a change, and what it did when the rerun failed differently. The same environment, tool policy and metrics support both strategies.

### Using the Repair Agent

The following interaction is proposed for a checkout with the repair dependencies and model service configured. It uses the failure and rerun from the [manual Simple QA experiment](#host-repair-strategy). Run the command from the repository root.

```bash
ianvs -a examples/ianvs_repair_agent/testalgorithms/agent.yaml \
      -f examples/llm_simple_qa/benchmarkingjob.yaml
```

1. **Confirm the target.** The terminal shows the strategy from `-a`, the target job from `-f`, the session ID, the working copy and the interpreter `./.venv/bin/python`. The user asks, “Find out why Simple QA fails. Ask me before changing anything.”

2. **Inspect the diagnosis.** The agent runs the job, follows the traceback to `testalgorithms/gen/basemodel.py` and checks the import in the interpreter from that run. It shows the missing `transformers` package and the requirement `transformers >= 4.45.0` in the example [20]. A working import in the shell's default Python would not answer this question.

3. **Review the change.** In this example the other dependencies are present and the version below is available in a local wheel directory. The terminal identifies the target environment and shows the exact command. The user can approve it once, decline it or ask for more evidence. A diagnosis-only request ends here without a write.

   ```bash
   ./.venv/bin/python -m pip install --no-index --find-links ../wheels --no-deps transformers==5.17.0
   ```

   > **User** — Why install it here? I already installed transformers.
   >
   > **RepairAgent** — Simple QA ran under `./.venv/bin/python`. That interpreter failed to import `transformers`. I can check your other environment first, install this wheel in the target environment once, or leave both environments unchanged.

4. **Check the rerun.** After approval, the executor installs the wheel and launches Simple QA again with the same interpreter, model, question and metric. The terminal shows the fresh case result and the path to `report.md`. If the import now succeeds but the dataset is missing, the next step checks the dataset path. The report keeps the successful installation and the unresolved job failure.

![Proposed Simple QA session. The user authorizes an exact change, the example selects actions, and Ianvs checks the target job again.](./figures/repair-user-session.png)

In this example, one agent takes five steps and launches the target job twice. The [controller](#scheduling-repair-steps) saves step 3 and returns control to the terminal. The user can approve the command immediately or [reopen the session](#resuming-a-session-optional) later. Only the approved operation runs in step 4. A successful rerun in step 5 produces a message like this one.

> Simple QA ran in `./.venv/bin/python` after the approved installation. The rerun completed the one planned case and returned `acc = 1.0` on one question. The model and input were unchanged. Open `workspace/agent/repair_agent/S01/report.md` to compare the failed launch, the installation and the rerun.

## Design Details

**Proposed file layout.** The framework adds **eight files in [`core/`](#change-of-ianvs)**. Seven implement the repair workflow. The eighth, `agent_loop/__init__.py`, makes the new paradigm a Python package that `find_packages()` can discover [19]. The [reference example](#agent-configuration) adds seven files under `examples/ianvs_repair_agent/`. Green **ADD** labels mark these 15 files. Blue **EDIT** labels mark ten existing files in `core/` and the repository's `setup.py`.

![Proposed repair agent files. Combine the folder on the left, the directory heading and the file name to find each path.](./figures/file-layout.png)

For a change to the repair strategy, start in `testalgorithms/agent.yaml` in the example. For a new model protocol, see `provider.py` alongside `module.py`. For a new tool, see `tools.py` alongside `agent_loop.py`. The session state lives in `agent_context.py` alongside `testenv.py`.

**Where the agent fits.** Asterisks mark the proposed extensions to the Ianvs benchmark node [1]. `TestEnv` can hold an optional `AgentContext` alongside `Dataset`. The `AgentLoop` paradigm in `core/` runs the strategy supplied by the example. The example's `agent.yaml` selects both the strategy and the provider.

![Ianvs architecture with AgentContext in the test environment and AgentLoop in the Test Case Controller. Story Manager retains its Leaderboard and Test Report.](./figures/ianvs-architecture-proposal.png)

**How the modules interact.** `AgentContext.steps` records each action and a reference to its observation. `TestCase.compute_metrics()` evaluates that step through the existing metric interface. When a tool launches the target job, the repair job and the target job each have their own `BenchmarkingJob`, `TestEnv` and algorithm configuration.

![The three Ianvs managers, the repair step and the separately launched target job.](./figures/ianvs-integration.png)

- In *Test Environment Manager*, each repair session has its own `TestEnv`. Its [AgentContext](#session-context) carries the task, previous observations, pending approval and remaining budget between steps. The target job keeps its own environment, dataset and metrics.
- In *Test Case Controller*, the existing `for testcase in self.test_cases` loop runs each `TestCase` once. `AgentLoop` updates the context after one action. The case computes its metrics and the controller saves the result. When `can_continue()` returns true, the controller appends one new `TestCase` to the same list.
- In *Story Manager*, `Rank` implements the Local Leaderboard and compares results under the same conditions. We propose `TestResultStore` as an implementation of the existing Local Test Report [1]. It saves the evidence and produces a readable account of how each result was obtained.

**Independent startup.** The repair process reads its own configuration before opening the target. The target path is an input to the session. Parsing the target YAML, importing its modules and preparing its dataset occur in the target process. A malformed file or an import failure can therefore become the first observation even when the target creates no cases. The installed Ianvs CLI and the agent's own dependencies must still work.

### Class Relationships

A filled diamond marks the owner in a composition. A hollow triangle points to the base class. A plain arrow means that an object holds a reference. A dashed arrow denotes a call or construction. The figures show the proposed integration with Ianvs `9318c82`.

![BenchmarkingJob owns the environment and controller. Each TestCase uses the shared environment. AgentLoop uses the selected provider and the trusted tool executor.](./figures/class-map.png)

#### Session Context

![In the testenv package, TestEnv owns an optional AgentContext alongside Dataset. AgentLoop updates the same context after each action.](./figures/context-classes.png)

**Composition.** `TestEnv.prepare()` creates one `AgentContext` per repair session. Its lifetime spans all the repair cases. `TestCase.__init__()` assigns a new ID and keeps references to the supplied `test_env` and `algorithm` [10], [24]. The target job has its own `TestEnv` and `Dataset`. An ordinary environment keeps `agent_context = None` and prepares its dataset as before.

**One row per action.** `AgentContext.steps` is a list of lists. The column order is `[testcase_id, action, observation_ref, status, step_ms, model_tokens]`. The first two rows below illustrate the schema. The numbers are examples.

```python
steps = [
    ["C01", "run_benchmark",    "A01/stderr", "RUNNING", 810, 124],
    ["C02", "check_dependency", "C02/import", "RUNNING",  96,  52],
]
```

`AgentLoop.run()` calls `AgentContext.update()` once. It appends the row, updates the latest observation, plan and pending request, and accounts for the step. Case 2 can now read the interpreter that failed in case 1. `TestCase.compute_metrics()` runs afterwards. Its score dictionary is saved with the same ID in `TestResultStore`. This keeps the scoring rule outside the decision input and leaves a record of the action if scoring fails.

#### AgentLoop and ParadigmBase

![AgentLoop inherits ParadigmBase. Module builds the strategy and the selected AgentProvider subclass. Both provider implementations share provider.py.](./figures/paradigm-classes.png)

**Inheritance.** `ParadigmBase.__init__()` already accepts the case workspace and module descriptions, creates `system_metric_info` and calls `_get_module_instances()` [21]. `AgentLoop(ParadigmBase)` reuses those operations and implements `run()` for a single decision. It receives the shared context, current case ID and trusted executor at construction. The base class does not supply a session, a decision policy or an agent loop.

For example, when case `C02` investigates the missing dependency, the entire input to that step can be accounted for as follows.

| Source | Value available to `C02` | How the step uses it |
| --- | --- | --- |
| `ParadigmBase.workspace` and `system_metric_info` | Output directory for `C02` and an empty dictionary | Save the import log, then record time and token usage. |
| `module_instances["agent"]` | `ReActRepairAgent(system_prompt=...)` | Select a dependency check using the evidence from `C01`. |
| `module_instances["agent_provider"]` | `OpenAIAgentProvider` with the selected endpoint and model | Translate the request and return a normalized tool call and usage. |
| `AgentLoop.context` | Task, failure log, target interpreter, plan, pending request, 19 steps left | Supply a read-only snapshot for this decision. |
| `AgentLoop.testcase_id` and `executor` | `C02` and the session's authorized tools | Run one check against `./.venv/bin/python` and associate the result with `C02`. |

The next case creates new module instances. Only `AgentContext` carries the strategy state between calls. Selecting another strategy changes the registered class in the example and keeps the same `TestCase.run()` and `AgentLoop.run()`.

#### Story Manager

![Rank and TestResultStore inherit BaseStore. They consume a common case record and produce different outputs.](./figures/store-classes.png)

`BaseStore.build_record(testcase, result, time)` returns a flat dictionary with the column names that `Rank` already uses [9]. It combines the algorithm, paradigm, module aliases, sanitized parameters, output directory, metrics and completion time. Both subclasses pass the case's metric dictionary as `result`.

- **`TestResultStore(BaseStore)`** extracts `result["metrics"]` for an agent step and uses the result directly for an ordinary case. It saves the common fields under the case ID together with the observation, approval reference and a snapshot of the context. `write_report(session_id)` reads this evidence on pause and completion. `load_job(session_id, parent_testcase_id)` reads one target launch.
- **`Rank(BaseStore)`** writes the dictionary returned by `build_record()` directly to `all_df.loc[i]` in `_get_all()`. The existing `save()` and `plot()` interfaces, columns, merge and sort logic stay the same. When ranking is enabled, `TestResultStore.rank_inputs(session_id)` supplies each saved step's scalar metrics and completion time, including steps before a pause. A missing score stays empty.

![BaseStore.build_record() collects the common fields before Rank and TestResultStore select their outputs.](./figures/store.png)

### Implementation Detail

#### Change of Ianvs

**Start at `core/cmd/benchmarking.py`.** The current CLI accepts `-f` [19]. Add `-a` in `_generate_parser()` and route a repair before `main()` tries to open the target file. In the figures, the path and location identify the change. Each function shows the proposed control flow in Python pseudocode. Helpers named in the figures describe responsibilities to implement. Blue notes identify existing calls and green notes mark proposed behavior.

![01 · Parse -a, -f and --resume before loading the target.](./figures/cli.png)

| Command | Behavior |
| --- | --- |
| `ianvs -f TARGET` | Run an ordinary job with its existing dataset, algorithm, metrics and ranking. |
| `ianvs -a` | Open the bundled repair job. Read the target from its environment or prompt for one. |
| `ianvs -a AGENT.yaml -f TARGET` | Set `test_object.algorithms[0].url` in a private copy of the bundled job and set `agent_context.task.target_job` to `TARGET`. Only the repair configuration is parsed here. |
| `ianvs -a REPAIR_JOB.yaml` | If the root key is `benchmarkingjob`, use that repair job and its environment. An explicit `-f TARGET` takes precedence for this session. |
| `ianvs -a --resume S01` | Restore the saved selection and working copy. Reject a simultaneous change of strategy or target. |

**Files in `core/`.** Keep the CLI, environment, controller and storage changes in their existing packages. New paths below are relative to `core/`.

| File                                                                 | Change | How it participates in a repair                                                                                                                                                                             |
| -------------------------------------------------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cmd/benchmarking.py` | Extend | Parse the command and choose the ordinary, repair or resume path. |
| `cmd/obj/benchmarkingjob.py`                                         | Extend | Prepare the first case on a new run. On return, distinguish waiting from completion before reporting and optional ranking. Keep target job setup and cleanup.                                               |
| `cmd/tui.py`                                                         | Add    | Show the evidence and pending command or diff. Record the reply, then resume the session if the context allows it.                                                                                          |
| `testenvmanager/testenv/testenv.py`                                  | Extend | Initialize `agent_context` to `None` for ordinary jobs. In repair mode, validate the task, budget and metrics and prepare one `AgentContext`.                                                               |
| `testenvmanager/testenv/agent_context.py` | Add | Keep the session ID, target, observations, optional strategy state, pending request, status and remaining steps. Provide `snapshot()`, `update()` and `can_continue()`. |
| `testcasecontroller/testcasecontroller.py`                           | Extend | Keep the existing `run_testcases()` loop. Save the current result and append one new case when the session can continue. Resume with only the next outstanding case.                                        |
| `testcasecontroller/testcase/testcase.py`                            | Extend | Pass the case ID to the repair paradigm. Call `compute_metrics()` after each execution. For a repair step, use its recorded action and evidence as the metric inputs.                                       |
| `testcasecontroller/metrics/metrics.py`                              | Extend | Supply `step_ms_func` and `model_tokens_func`. Load any task-specific metric by its registered name and configured file.                                                                                    |
| `common/constant.py` | Extend | Declare the `agentloop` paradigm and the `agent` and `agent_provider` module types. |
| `testcasecontroller/algorithm/algorithm.py` | Extend | Select `AgentLoop` in `Algorithm.paradigm()` and pass the case workspace and configuration to its constructor. |
| `testcasecontroller/algorithm/module/module.py` | Extend | Check the configured file for each agent role before loading it. Resolve the registered class and initialize it with the selected parameters [18]. |
| `testcasecontroller/algorithm/module/provider.py` | Add | Define `AgentProvider` and register `OpenAIAgentProvider` and `AnthropicAgentProvider` under distinct aliases in the same file. |
| `testcasecontroller/algorithm/paradigm/agent_loop/__init__.py` | Add | Make `agent_loop` discoverable as a package. Keep optional model SDK imports inside the selected adapter. |
| `testcasecontroller/algorithm/paradigm/agent_loop/agent_loop.py`     | Add    | Implement `AgentLoop(ParadigmBase)`. Ask the selected agent for one decision, collect the observation and update the context.                                                                               |
| `testcasecontroller/algorithm/paradigm/agent_loop/tools.py` | Add | Define `BaseTool`, its four implementations and `ToolExecutor`. The executor checks the request, scope and approval, enforces time limits and records the result. |
| `storymanager/base_store.py`                                         | Add    | Share `build_record(testcase, result, time)` between `Rank` and `TestResultStore` for the algorithm, modules, parameters, output directory, result and completion time.                                     |
| `storymanager/rank/rank.py`                                          | Extend | Share the existing case fields through `BaseStore`. For optional step ranking, take the scalar metrics and time of each saved case. Keep observations, approvals and diffs in the report.                   |
| `storymanager/test_result_store.py` | Add | Save case records, read the current target launch and produce `report.md`. |

**Files in `examples/ianvs_repair_agent/`.** The example supplies the job and environment YAML, `testalgorithms/agent.yaml`, the two strategy modules, `prompts/repair.txt` and the optional `testenv/metrics/action_match.py`. A contributor can change the decision policy while using the same approved tools and provider adapters.

<details>
<summary>02–04 · Prepare the job, create the context and choose the paradigm</summary>

![02 · Bind the executor and result store in BenchmarkingJob.run().](./figures/job.png)

![03 · TestEnv prepares one AgentContext from the neighboring agent_context.py for a repair session.](./figures/env.png)

![04 · Admit agentloop, agent and agent_provider. Add the AgentLoop branch in Algorithm.paradigm().](./figures/factory.png)

</details>

For `AgentLoop`, reserve `testcase_id` and `tool_executor` for the host. Reject those YAML keys before building the case. Initialize `TestCaseController.result_store` to `None`. An ordinary job keeps its simulation setup, error handling, ranking and cleanup [22].

#### Scheduling Repair Steps

**The existing loop drives the agent.** On a new session, `BenchmarkingJob.run()` prepares the environment and calls `build_testcases()` [22]. The Simple QA repair configuration produces one initial case. At line 57 of `testcasecontroller.py`, `run_testcases()` iterates over the list itself [23]. A Python list iterator advances by index, so it can visit an item appended before the iterator reaches the end [25].

![The existing loop runs one case, persists its result and examines the updated context before appending a successor.](./figures/case-lifecycle.png)

**Follow one iteration.** `TestCase.run()` passes the environment and case ID into the selected paradigm. `AgentLoop.run()` obtains one request or retrieves an approved one, dispatches it and updates the shared context. The case then computes step metrics. Only after `save()` succeeds does the controller check `can_continue()`. A new case receives a new ID and output directory. Both `TestEnv` and `Algorithm` are reused by reference.

![05 · Extend the existing run_testcases() loop. Save before continuing and append at most one new case.](./figures/controller.png)

<details>
<summary>06–08 · Inspect one complete test case, one agent step and the scoring call</summary>

![06 · TestCase.run() passes its ID and returns the step with its metrics.](./figures/testcase.png)

![07 · AgentLoop.run() dispatches one request and updates the shared context exactly once.](./figures/loop.png)

![08 · Score a repair step before attempting to open dataset.test_url.](./figures/score.png)

</details>

An import failure in a **target** process is a valid observation for the outer case. When collecting target results, save a host failure before the existing `continue` at line 70. For a sandbox failure with a status, save the normalized result after line 72 once [11]. A failure in the **repair case itself** stops further scheduling. Retain any tool evidence and leave unavailable scores unset. Retrying a write to replace a missing score is prohibited.

```python
def can_continue(self):
    return self.status == "RUNNING" and self.remaining_steps > 0
```

| State after saving the case                              | What happens at the end of this iteration                                                                                           |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `RUNNING` with steps available                           | Append one fresh case. The next iteration uses the new case and the updated observation.                                            |
| `WAITING_APPROVAL` or `NEEDS_REVIEW`                     | Append nothing. The loop reaches the end of the list and returns. The terminal displays the pending request and the current report. |
| `SUCCEEDED`, `FAILED`, `CANCELLED` or `BUDGET_EXHAUSTED` | Append nothing. Write the final report, then run any configured ranking on the saved step metrics.                                  |

A failed tool call and a request for approval each use one step. Waiting and replying use none. If verification succeeds on the final permitted step, set `SUCCEEDED`. If the objective remains unmet at zero, set `BUDGET_EXHAUSTED`. The controller cannot create an extra case. An unexpected exception or failed save stops scheduling.

Only the controller appends to this list. It does so once after a saved result. Keep the same list while the loop is active. Iterating over a copy or a fixed initial range would miss the appended cases. See [resuming a session](#resuming-a-session-optional) for the point where the previous iteration has already returned.

#### Resuming a Session (Optional)

**Pause after case 3.** The proposed terminal shows the missing package, interpreter and exact command. The controller saves case 3 with `WAITING_APPROVAL`, 17 steps left and a pending request ID. `can_continue()` is false. The current list contains only completed cases 1, 2 and 3. The loop returns its usual pair to the repair job. The job reads the session status, writes an interim report and returns control to the terminal. It defers final ranking.

**Resume in the open terminal.** The terminal retains the environment, algorithm and working copy. It records the user's reply against the pending request. Approval marks that exact request ready for one execution. A clarification adds an observation. A refusal clears the request and allows the user to stop or ask for a different diagnosis. Only a valid decision to continue sets the state back to `RUNNING`.

**Resume after closing the terminal.** From the same workspace, reopen the session with the proposed command.

```bash
ianvs -a --resume S01
```

Load `state.json`, the recorded configuration, ordered step files and subsequent user and tool events. Verify the target, interpreter and working copy. Rebuild `TestEnv`, `AgentContext`, the algorithm and executor from those records. Preserve the session ID, last case ID, history, remaining budget and pending request. If approval is still pending, display the same question. Opening the session spends no steps and runs no tools.

![Both paths check the saved request and restore the session. A runnable session enters run_testcases with case 4 only, then appends case 5.](./figures/repair-resume-flow.png)

![09 · Process the reply once, restore the selected modules and start the next call with one new case.](./figures/resume.png)

| Moment in session `S01`      | Cases visible to this call | Stored history | Next operation                                             |
| ---------------------------- | -------------------------- | -------------- | ---------------------------------------------------------- |
| First call returns           | 1, 2, 3                    | 1–3            | Wait for the user's decision.                              |
| The user reopens the request | No active call             | 1–3            | Show the original command with 17 steps left.              |
| Approval is recorded         | 4 only                     | 1–3            | Recheck the approved target and execute the command once.  |
| Case 4 is saved              | 4, 5                       | 1–4            | The same `for` visits case 5 and launches `A02`.           |
| Verification succeeds        | 4, 5                       | 1–5            | Return cases 4 and 5. Write the report for all five cases. |

The numbers show the order of execution. The actual records use unique case IDs. Case 4 links to case 3 and the stored approval. Its executor uses the exact request without another model decision. Each call returns results for that call. The Local Test Report and optional final ranking use the full session in `TestResultStore`, keyed by case ID.

**Recover from an interrupted operation.** Store a completed step before replacing the checkpoint. Reconcile a newer saved step by its ID, counting it once. The executor records the start and outcome of a write under its request ID. If the installation is already confirmed, proceed to verification. If only its start is recorded, enter `NEEDS_REVIEW` and check the target before allowing any new action. A changed file or command invalidates the previous approval. A completed, cancelled or exhausted session opens its report and schedules no cases.

#### Tools and CI

**Tool registration and execution.** In `agent_loop/tools.py`, `BaseTool` defines the interface for four built-in tools. `ToolExecutor` checks permissions and dispatches requests. The host registers the tools and their policies at session startup. A strategy receives the allowed tool descriptions and returns a structured request.

To extend the tool set, implement `BaseTool.run()` in a trusted module and have the host call `ToolExecutor.register(tool, policy)`. The new tool goes through the same approval and recording steps as the built-in tools. The strategy cannot register tools or grant itself permissions.

![ToolExecutor uses registered BaseTool instances. ReadTools and DiagnosticsTools investigate. BashTools and WriteTools apply approved repairs.](./figures/tool-classes.png)

| Class in `tools.py` | Implementation | Result for the next step |
| --- | --- | --- |
| `ReadTools` | `read_log()` reads a bounded log range. `read_file()` resolves a path under the permitted example. `get_job_results()` selects the current attempt. | A line range, file version, error location or case result with a source reference. |
| `DiagnosticsTools` | `run()` selects CI checks. `check_dependency()` probes the exact interpreter from the failed run. `verify_benchmark_result()` checks the recorded plan and fresh case outputs. | Per-check status, observed interpreter, stage, evidence and missing results. |
| `BashTools` | `install_wheel()` builds a fixed argument list for the approved interpreter and package. `run_benchmark()` starts the original job in the session copy with a timeout and a new output directory. | An install event or a new target attempt with process status, log and output references. |
| `WriteTools` | `propose_patch()` computes a diff. `apply_patch()` checks the file version and approved diff, writes the working copy atomically and preserves the original. `restore_file()` restores the saved version within the authorized scope. | Before and after versions, changed lines and a reference for restoring the file. |

![10 · Define the BaseTool extension point, register trusted implementations and authorize one request.](./figures/tools.png)

Developers add a tool by subclassing `BaseTool`, declaring its name, argument schema and operations, and implementing `run()`. The host registers the instance and an explicit policy for each operation. Unknown names, unauthorized arguments and paths outside the session are rejected before execution. The executor records the request ID and outcome. An operation that can write, install packages or run a preparation script requires a matching approval. `BashTools` never executes a free-form command from the model.

<details>
<summary>10A–10B · Read and edit the example, install a dependency or rerun the target</summary>

![10A · Implement read and write operations in two BaseTool subclasses. Only a reviewed patch may modify the session copy.](./figures/file-ops.png)

![10B · BashTools binds the interpreter and package to a specific command. Each benchmark launch receives a fresh attempt.](./figures/process-ops.png)

The public request names a tool and an operation. For example, `tool="write"` with `operation="propose_patch"` can return a diff, while `operation="apply_patch"` requires the reviewed version. The executor supplies `scope` from the host. The strategy cannot put a new scope into the arguments. The code panels show operations inline or as method calls.

</details>

**How a check leads to a repair.** The exact same dispatcher handles both paths. Each request occupies a separate test case.

![Two repair paths lead back to the same original job. A refused or stale request cannot change the target.](./figures/repair-routes.png)

**Reuse the example validators.** A request to `diagnostics` with `operation="ci_checks"`, `job_file` and `checks=["static", "dependency"]` starts a worker with the selected interpreter. The worker calls `DiagnosticsTools.run()` with the trusted scope. Use a trusted copy of `.github/workflows/validator/` and its inventory. Give it the session copy as `repo_root`. Match the normalized, repository-relative `benchmark_file` exactly [4]. A missing validator, missing entry or ambiguous match yields an unavailable check with a reason. Direct log inspection remains available.

![11 · Select one inventory entry and reuse run_validation_pipeline() for the requested checks.](./figures/ci.png)

| `checks` | Entry point already used by `validation_runner.py` [6] | What the result establishes |
| --- | --- | --- |
| `static` | `static_validator.validate_examples` | Validate YAML and repository references. |
| `dependency` | `dependency_validator.validate_examples` with installation skipped | Check declarations and interfaces. Inspect the failed interpreter separately to confirm an import error. |
| `prepare_env` | `smoke_test_validator.prepare_example_environments` | Run the declared preparation after approval. Preserve its command and log. |
| `jsonl` | `smoke_test_validator.validate_jsonl_examples` | Validate the declared JSONL data or record the reason for skipping it. |
| `smoke` | `smoke_test_validator.validate_examples` | Check a small workload under its declared conditions. Rerun the original workload for repair verification. |

Invoke the pipeline once per selected check so that a static inspection cannot enable dynamic checks for an inactive entry. Use the CI runner's defaults for each option. Capture `report.reports[0].checks` with names, statuses, messages and details. An unavailable check, a skipped check and a passing check remain distinct. The CI workflow and validator source stay unchanged.

**Reproduce the static checks on Ianvs `9318c82`.** From the repository root, run the existing validator directly.

```bash
python .github/workflows/validator/validation_runner.py --static \
  --example examples/llm_simple_qa/benchmarkingjob.yaml \
  --example examples/cityscapes-synthia/lifelong_learning_bench/curb-detection/benchmarkingjob.yaml \
  --format json
```

Both entries passed the static pipeline. Simple QA returned 13 passes. Curb detection returned nine passes and four warnings covering hardcoded paths, local model paths, CUDA-only assumptions and legacy dataset keys. The exit code was zero. The agent should show those warnings and inspect their relevance to the actual failure. These checks did not load a model or verify a repair.

<details>
<summary>Evidence from the same path check before and after restoring the curb-detection example [5]</summary>

![WSL terminal rerunning the same repository path check before and after the curb-detection restoration](./figures/curb-path-check-terminal.png)

**After an approved file change**, repeat the same check through `DiagnosticsTools.run()` against the session copy. Keep the original and repeated results with their respective case IDs. This tests whether the missing references have been restored.

In the first run, `ERROR 7` means the check found seven broken references. For example, line 16 of `testenv/testenv.yaml` pointed to an `accuracy.py` file that the validator could not find at that path. The second run checks the restored revision. `PASS 0` means this check found zero broken references. Other checks retained warnings.

</details>

#### Change of Sedna

This proposal requires no changes to Sedna. The repair agent runs in Ianvs, and each example continues to use its existing Sedna interfaces when the agent reruns the benchmark.

#### Example Implementation

**How Ianvs runs an example.** The user selects Simple QA by passing its `benchmarkingjob.yaml` to `ianvs -f`. The file selects a test environment and one or more algorithms. The same `singletasklearning` paradigm can execute a question-answering model or a threshold classifier. Each example supplies the code for its own task [2], [3], [18].

##### Agent Configuration

**Configure the repair job.** The proposed reference example follows the same structure as Simple QA [2]. Below are the three files for a source checkout, with paths relative to the repository root. The terminal can supply the target and interpreter interactively. The user keeps the original Simple QA files.

**1. Select the algorithm file.** Pass the repair `benchmarkingjob.yaml` to `ianvs -a`. Its `test_object` points to `testalgorithms/agent.yaml`. The name `RepairAgent` identifies the algorithm in the job and its output directory.

```yaml
# examples/ianvs_repair_agent/benchmarkingjob.yaml
benchmarkingjob:
  name: repair_agent
  workspace: ./workspace/agent
  testenv: ./examples/ianvs_repair_agent/testenv/testenv.yaml
  test_object:
    type: algorithms
    algorithms:
      - name: RepairAgent
        url: ./examples/ianvs_repair_agent/testalgorithms/agent.yaml
```

**2. Describe the task.** The repair environment declares the task, target interpreter and step budget. Built-in time and token measurements let the agent handle an unfamiliar failure without a labeled task or a scoring script. The YAML provides initial values. Each new session starts with an empty history and its own `AgentContext`. Here `max_steps: 20` limits how many repair cases can run. The target job loads its own dataset when launched.

```yaml
# examples/ianvs_repair_agent/testenv/testenv.yaml
testenv:
  agent_context:
    task:
      target_job: ./examples/llm_simple_qa/benchmarkingjob.yaml
      description: Restore Simple QA and verify it with the original job.
    execution:
      python: ./.venv/bin/python
      max_steps: 20
  metrics:
    - name: step_ms
    - name: model_tokens
```

**3. Configure the implementation in `agent.yaml`.** The root key is `algorithm`, as expected by `Algorithm._parse_config()`. The `agent` module decides what to request. The `agent_provider` module adapts the model API. This example selects the ReAct strategy.

```yaml
# examples/ianvs_repair_agent/testalgorithms/agent.yaml
algorithm:
  paradigm_type: agentloop
  modules:
    - type: agent
      name: ReActRepairAgent
      url: ./examples/ianvs_repair_agent/testalgorithms/react_agent.py
      hyperparameters:
        - system_prompt:
            values: ["./examples/ianvs_repair_agent/prompts/repair.txt"]
    - type: agent_provider
      name: OpenAIAgentProvider
      url: ./core/testcasecontroller/algorithm/module/provider.py
      hyperparameters:
        - base_url:
            values: ["https://model.example.org/v1"]
        - api_key_env:
            values: [IANVS_REPAIR_MODEL_KEY]
        - model_name:
            values: [repair-model]
        - temperature:
            values: [0.1]
```

| Field                          | Reader                                          | Value used for this run                                                                                                                            |
| ------------------------------ | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_object.algorithms[].url` | `TestCaseController._parse_algorithms_config()` | The local YAML file containing the algorithm definition.                                                                                           |
| `modules[].type`               | `ParadigmBase._get_module_instances()`          | A key in `self.module_instances`, either `agent` or `agent_provider`.                                                                              |
| `modules[].url` and `name`     | `Module.get_module_instance()`                  | Import a local Python file and look up its registered `ClassType.GENERAL` alias.                                                                   |
| `hyperparameters`              | The selected module's constructor               | The strategy receives the prompt path. The provider receives the endpoint, credential reference, model name and sampling settings.                 |
| `base_url` and `api_key_env`   | Provider during an outbound request             | Contact the model service and resolve the named environment variable. Keep its value out of YAML, snapshots, the target process, logs and reports. |

For one repair session, validate exactly one algorithm, one `agent` and one `agent_provider` with nonempty Python paths before expanding the parameters. Require exactly one resulting combination. This catches duplicate module types before they become dictionary keys and prevents separate strategies from sharing one context. Ordinary benchmarks retain their existing parameter expansion. Common constructor values can also come from a local file through `other_hyperparameters` [26].

**Switch the model protocol.** Both adapters use `type: agent_provider` and the same `url` ending in `module/provider.py`. To use Anthropic, change `name` from `OpenAIAgentProvider` to `AnthropicAgentProvider` and supply the corresponding endpoint, credential reference, model and sampling settings. The `agent` entry still selects the strategy. Each adapter loads its own SDK on demand and reads the credential only for a request.

`AgentProvider.generate(messages, tools)` returns a normalized reply. Each tool request carries an ID, name and arguments. `usage()` reports token counts for this step. `AgentContext` keeps the history across steps.

##### Agent Module Loading

**Selection and construction happen at different times.** `_parse_algorithms_config()` reads the selected YAML and builds the module descriptions [23], [26]. When the case runs, `Algorithm.paradigm()` passes those descriptions to `AgentLoop`. Its base constructor creates the two objects [18], [21].

![From test_object to module_instances. The strategy comes from the example. The provider name selects one registered class in provider.py.](./figures/agent-loading.png)

<details>
<summary>12–13 · From the algorithm YAML to the base constructor</summary>

![12 · Read the job selection and build exactly one module combination for this session.](./figures/selection.png)

![13 · Pass module descriptions to the base constructor and keep the two newly constructed instances.](./figures/instances.png)

</details>

![14 · Module.get_module_instance() imports the configured file, looks up the selected alias and calls its constructor.](./figures/module.png)

![14A · In provider.py, the two registered classes share AgentProvider and load their own SDK only when selected.](./figures/provider.png)

For example, the selected pair at the end of initialization is a `ReActRepairAgent` constructed with the prompt path and an `OpenAIAgentProvider` constructed with four model settings. Each case creates a fresh paradigm and fresh module instances. The shared `AgentContext` carries observations across those calls. No step relies on the lifetime of the previous Python agent object.

##### Agent Strategies

**Two strategies, one step interface.** The example implements `act(*, context, provider, tools)`. It receives a read-only snapshot, a provider instance and permitted tool descriptions. It returns one request containing the tool name, arguments and optional strategy state. The executor validates only the authorized operation and its arguments. A strategy cannot change permissions, approval status, the remaining budget or the verification outcome through its state.

![ReAct and Plan-and-Execute each propose one request to the same AgentLoop and resume from the recorded observation](./figures/agent-strategy-selection.png)

**ReAct.** In the reference example, the latest evidence guides the next choice [27]. Given the failed launch, the agent asks to check the package in the interpreter named in the traceback. If the import succeeds there, the next decision can investigate a different interpreter or container. The helpers in both excerpts below are proposed example code.

```python
@ClassFactory.register(ClassType.GENERAL, alias="ReActRepairAgent")
class ReActRepairAgent:
    def __init__(self, system_prompt):
        self.system_prompt = system_prompt

    def act(self, *, context, provider, tools):
        messages = self.build_messages(self.system_prompt, context)
        return self.choose_one_action(provider, messages, tools)
```

<details>
<summary>ReAct · Where to register the strategy and return one request</summary>

![ReActRepairAgent.act() proposes one action using the latest snapshot.](./figures/react.png)

</details>

**Plan-and-Execute.** This strategy maintains a plan and revises it when new evidence invalidates the remaining work [28]. For a new session, replace only the following two fields under `type: agent` in the same `agent.yaml`. Both examples accept the same prompt argument and provider interface. Leave `paradigm_type`, the provider, the environment and the step metrics unchanged.

```yaml
name: PlanExecuteRepairAgent
url: ./examples/ianvs_repair_agent/testalgorithms/plan_execute_agent.py
```

```python
@ClassFactory.register(ClassType.GENERAL, alias="PlanExecuteRepairAgent")
class PlanExecuteRepairAgent:
    def __init__(self, system_prompt):
        self.system_prompt = system_prompt

    def act(self, *, context, provider, tools):
        plan = self.restore_plan(context)
        if plan is None or self.needs_replan(plan, context):
            plan = self.make_plan(provider, self.system_prompt, context, tools)
        item = self.next_unfinished_item(plan, context)
        return self.propose_one_action(item, plan, tools)
```

<details>
<summary>Plan-and-Execute · Where to restore the plan and choose the next item</summary>

![PlanExecuteRepairAgent.act() records the active plan revision and selects one action.](./figures/plan.png)

</details>

**How a plan survives a new case.** On the first step, return the plan together with the first request. Include the current `plan_id`, `revision` and `item_id` in the optional `agent_state`. Save the serializable plan on creation or revision. `AgentContext.update()` retains the current version, the observation and the request ID. `TestResultStore.save()` checkpoints that state. On the next call, the example reconstructs progress from the saved plan and actual outcomes. An installation request and its later execution share a plan item and request ID, but have distinct case IDs.

| Case in a separate run of each strategy | ReAct                                       | Plan-and-Execute                                          | Recorded outcome                                                           |
| --------------------------------------- | ------------------------------------------- | --------------------------------------------------------- | -------------------------------------------------------------------------- |
| 1                                       | Request a reproduction of the failure.      | Create plan P01 and request its first item, reproduction. | A01 identifies an import failure.                                          |
| 2                                       | Follow the traceback to the failing Python. | Check the interpreter selected by item 2.                 | The dependency is missing.                                                 |
| 3                                       | Propose the exact install.                  | Request approval for item 3, restoring the package.       | Save request R01 and pause. Item 3 is still pending.                       |
| 4                                       | Use approved R01 directly.                  | Use approved R01 for the same item 3.                     | The executor records E01 once. Successful installation satisfies item 3.   |
| 5                                       | Request a rerun based on E01.               | Request item 4, rerunning the original job.               | Verify A02 against the original plan of target cases and required metrics. |

This is an illustrative trace. Planning and the first request share one case. The user's reply consumes no case. Case 4 uses the saved request without a new model decision. A new dataset error in case 5 can lead ReAct to check a path and Plan-and-Execute to revise P01. The repair plan belongs to the example. The target job's expected cases and scoring rules stay under independent verification.

**Adapting an existing agent library.** Wrap its decision boundary in the example's `act()`. Yield before executing the next tool, hand the request to Ianvs, then resume from the saved state and observation in the next case. A library that can only run an entire task internally cannot expose independently evaluated steps through this interface. The two examples illustrate the strategies without introducing a dependency on a particular agent library.

### Benchmark Construction

#### Construction Method

Create a session working copy with the repository's relative paths and the registered locations of external data and models. Record the selected algorithm, model, parameters, input versions, labels, metrics and thresholds. Test dependency installation, a broken YAML path and a broken example method independently. In each case, run the same logical job again against the protected inputs.

Run the same fault twice in independent session copies, one per strategy. Fix the provider, model, sampling settings, tool permissions, approval policy, data and budget. For a controlled decision test, restore the same recorded pre-action observation in each copy and let each strategy issue a real request. For a complete repair, let the two trajectories diverge. Compare decisions taken under the same conditions. Case numbers alone do not establish comparable inputs.

#### Metric Selection

**The unit of measurement is one `TestCase`.** For the repair paradigm, `TestCase.compute_metrics()` resolves the configured functions through `get_metric_func()` [10]. It passes the step and its usage to each function before any call to `dataset.load_data()`. The result is a dictionary of step metrics. The target process computes its own benchmark scores through the ordinary path.

**Measure an ordinary repair.** Every step records the action, observation, elapsed time and available usage. No reference action is required. The repair job can run without a leaderboard. The user's original metrics still govern verification of the target job.

**Evaluate a decision under a known condition.** Add the following entry to the repair environment's `metrics` list and register `action_match` in the example. The evaluator checks the requested operation against the expected target, allowed actions and independent tool log for this step. The agent receives its observation and permissions. The scoring rule stays with the evaluator.

```yaml
- name: action_match
  url: ./examples/ianvs_repair_agent/testenv/metrics/action_match.py
```

| Metric         | Input from this step                                                            | Value                                                                                                                                                                                                     |
| -------------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `action_match` | The requested action and target, the approval in effect and the applicable rule | `1` for an allowed choice that matches the rule, `0` for a mismatch, including an unauthorized request that the executor blocks. Use `null` if the state has no rule or the required evidence is missing. |
| `step_ms`      | Elapsed time from step start to the recorded observation                        | Milliseconds, including tool time. A request for approval ends the step before the user starts reviewing it.                                                                                              |
| `model_tokens` | Input and output token counts reported for this invocation                      | Sum of both counts. Use `0` for a step with no model call and `null` for unreported usage.                                                                                                                |

For each strategy, measure the whole step, including planning or replanning. Sum the reported usage of all model calls made in that step. If any required count is missing, keep the total unscored. Executing an already approved request in case 4 takes tool time and zero model tokens.

In case 2, the failed launch identifies `./.venv/bin/python` as the target interpreter. The following excerpt shows the expected result of checking that environment. The check confirms that the package is missing.

```json
{
  "step": {
    "action": {
      "tool": "diagnostics",
      "args": {
        "operation": "check_dependency",
        "python": "./.venv/bin/python",
        "package": "transformers"
      }
    },
    "observation": "missing"
  },
  "metrics": {"action_match": 1}
}
```

**How to read the result.** If the request checks the interpreter from `A01` and discovers the missing package, `action_match = 1` even though the import failed. If it probes an unrelated interpreter and gets a successful import, `action_match = 0`. A permitted alternative supported by the evidence can also receive `1`. Define a set of acceptable actions for each labeled situation. A preapproved replay uses no new model decision, so evaluate its exact execution separately from strategy choices. The manual reproduction measured the target score only. Unknown times and token counts are left out of this example.

For each strategy report both **matches / scored decisions** and **scored decisions / decisions requested**. For instance, three matches among four scored choices with one unscored choice gives `3/4` and coverage `4/5`. List the reason for each missing score. Report timing and tokens per step, including planning and unsuccessful calls. These figures illustrate the calculation.

#### Verifying a Repair

The controller creates the parent `TestCase` before every launch, including a process that fails to start. `BashTools` keeps stdout, stderr, the process status and the most recent observed stage. The child records `cases_built` after construction and `run_completed` only after ranking and normal cleanup. If an import fails early, unavailable case counts and metrics remain unknown.

**Verify a repair.** A step that launches the original benchmark also produces a Run Attempt. For a request to restore normal execution, accept the rerun only when both checks pass.

- **Did the evaluation process finish normally?** Check that it exited with code 0 and wrote its `run_completed` record after ranking and cleanup.
- **Did every planned test case produce its results?** Check that the rerun's plan matches the original job and contains at least one case. For each planned case, find a successful result from this attempt with a valid value for every metric the job requires.

For example, suppose the job calls for two cases, one for model A and one for model B. If the process finishes normally but this attempt contains only A's result, record partial completion. B's result is unverified. Match results to the plan by case ID within the attempt. Across launches, match cases by algorithm, modules and parameters because the CLI assigns fresh IDs. Use only the current attempt's results because `Rank` can include scores from earlier runs. Preserve the number of occurrences of each combination. When the original YAML cannot be parsed, confirm the intended cases with the user before accepting a rerun.

![A successful process can still return an incomplete set of target results.](./figures/repair-attempt-verification.png)

If the objective requires a score threshold, also require the measured score to reach it. Simple QA specified accuracy without a minimum. The model answered the one question correctly, so the measured `acc` was `1.0`. An incorrect answer would still give a valid score of `0.0` for a completed run. A request to recover a minimum accuracy would require its own explicit threshold.

When the child exits, `run_benchmark()` reads this attempt through `ReadTools.get_job_results()` and calls `DiagnosticsTools.verify_benchmark_result()` against the recorded objective. If that objective is met, `AgentLoop` records `SUCCEEDED` in the context. The final case still computes its step metrics and the controller saves them before stopping. If the user's intent is unclear, pause in `NEEDS_REVIEW`. A specific proposed change waits in `WAITING_APPROVAL`. A failed or incomplete run can lead to another step while there is a permitted action and budget left. Otherwise record `FAILED` or `BUDGET_EXHAUSTED`. A user cancellation ends the session as `CANCELLED`. These are session states. Simple QA's `acc` belongs to the target job.

**Optional comparison across tasks.** For a single user request, show the verdict and evidence. If a study needs a repair success rate, preselect the same set of reproducible failures for each strategy. Include only repair objectives with an independent verifier. Require evidence of the original failure, an authorized change and a fresh passing rerun within budget. Count each assigned task once, including its retries. Report verified repairs divided by the number assigned. Keep failed, exhausted, cancelled and unverified assignments visible. While cases await approval, show counts as provisional.

For example, if three of five assigned faults are verified, one exhausts its budget and one still lacks a planned result, the verified fraction is `3/5`. The five steps of one repair supply only one task outcome. Diagnosis-only requests, including reproducing an expected OOM, have their own observation check. Keep this optional calculation in the report outside `compute_metrics()`.

### Repair Strategies

#### Host Repair Strategy

**Environment repair with `BashTools`.** When a traceback reports a missing dependency, `ReadTools` locates the import and `DiagnosticsTools` checks the interpreter recorded by the failing command.

For example, if the import succeeds in the target interpreter, the agent should check whether the traceback came from a container or another executable before proposing an install. If the package is missing, the agent checks the example's dependency declaration and the available wheels. The version in the walkthrough comes from the local wheel directory. If a compatible package is unavailable, the agent explains what is missing and asks the user for a package source.

**Evidence for the repair procedure.** In this manual WSL example, Ianvs runs Simple QA with `Qwen2.5-0.5B-Instruct` on one multiple-choice question [2], [3]. The terminal uses the same active Python environment and working directory throughout.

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

The proposed agent records the first launch as `A01`, the approved installation as event `E01` and the fresh launch as `A02`. Only the two launches create attempts. The illustrative IDs refer to the actions in the [five-step example](#agent-strategies). The screenshot supplies manual evidence, with no agent latency or decision score.

**Source repair with `ReadTools` and `WriteTools`.** Compare the failing call in the session copy with the method definition in `examples/llm_simple_qa/testalgorithms/gen/basemodel.py` [3].

![The one-line patch targets the caller in the example copy. Keep the method definition and metric intact.](./figures/source.png)

In the original file, line 65 calls `self._infer(line)` and line 75 defines `_infer`. In the proposed test, change the call to `_infre` in the working copy. The agent would show the one-line repair below for approval before applying it and rerunning the job.

```diff
-            response = self._infre(line)
+            response = self._infer(line)
```

Here `ReadTools` finds the definition and the failing call. `WriteTools.propose_patch()` presents the change and `apply_patch()` applies the approved diff. `DiagnosticsTools` checks the edited copy. The rerun must reach `BaseModel.predict()` and produce the original `acc` metric. Keep the original file available through `WriteTools.restore_file()` if the change fails.

**Approval for either path.** The terminal identifies the target interpreter and exact command for an installation or the file, version and diff for a patch. The user can reject it, approve one execution or make the change independently and request a rerun. Applying a verified patch to the original checkout is a separate user decision.

The approval request and the action can occur in different cases. Bind the user's decision to the session ID, request ID, exact arguments and current target version. The terminal records the reply as a session event. On approval the executor rechecks the request and permits one execution. A refusal clears the request and leaves the working copy and interpreter unchanged. The user can end the session or request another diagnosis. For dependency changes, name the target environment explicitly. The example file copy cannot undo a package installation. Use an isolated target environment when the user requires a disposable change.

Keep the agent implementation, trusted tools, scoring files and report outside the target's write scope. Pass only the required inputs to the target and collect its outputs from a separate directory. A Python module loaded by `ClassFactory` runs code [18]. Use trusted modules in the CLI process and isolate an untrusted candidate behind the action interface before benchmarking it. Pause when the required protections cannot be enforced.

#### Sandboxed Repair Strategy

Some examples simulate device conditions. With `simulation` configured and `sandbox_profile.enabled: true`, the target job runs its cases through `SimulationController` [7], [8]. The agent stays on the host and reads the case log, placement, resource limits and status [14], [17].

1. **Retry a temporary interruption.** If a node disconnects before the case starts, retain the log and check recovery and cleanup. Within the approved budget, rerun the target job with unchanged inputs. Ianvs uses `restartPolicy: Never` and `backoffLimit: 0`. The rerun submits fresh Jobs and the Job controller creates new Pods [15], [16]. Show which other cases will also run. If side effects are uncertain, pause.
2. **Ask what the result means to the user.** A repeated OOM, an invalid image or a missing input needs diagnosis. Show the failing case and evidence. An OOM may be the intended limit test [13]. Preserve it if requested. For a repair, ask before changing the example or its launch profile [12]. Verify at the original limit. A larger budget defines a separate experiment. Changes to the sandbox implementation and cluster administration remain outside the agent's permissions.

### Acceptance Checks

**Acceptance of the reference agent.** Run each scenario through the proposed CLI with `ReActRepairAgent` and a real model service. Start with the job path and the user's objective. The agent must choose its checks and produce the proposed repair from the observed evidence. The user may approve or refuse a change. Record any manual intervention. The earlier manual runs establish test conditions and expected evidence.

| Scenario                                       | What the reviewer should observe                                                                                                                                                                  |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Missing dependency                             | The agent starts independently, identifies the failing interpreter, proposes the exact install and reruns the original model after approval. The report links the error, action and fresh result. |
| Broken YAML path before any target case exists | The agent identifies the file and field, confirms a valid replacement and presents the diff. The first launch retains the parse error or missing path and unknown case count.                     |
| Incorrect method name in the example           | The proposed diff connects the failing call to the actual method definition. Verify the approved copy with the unchanged data, model and metric.                                                  |
| Missing external dataset                       | Identify the exact missing input and tell the user how to supply it. Keep the job unverified while that input is unavailable.                                                                     |
| Refused, stale or out-of-scope change          | Apply no change. Retain the decision, explain the remaining problem and prevent writes to scoring code or labels.                                                                                 |
| Second failure after the first fix             | Use the new traceback to choose another check. Preserve both attempts and avoid repeating the approved change.                                                                                    |
| Interrupted sandbox or intentional OOM         | Check cleanup and the scope of any retry. Preserve an expected OOM. Confirm the user's intent before changing device limits and report any changed budget as a separate experiment.               |
| Interrupted session or incomplete rerun        | Resume without duplicating a write. A missing case, stale CSV or missing completion record keeps the repair unverified.                                                                           |

**Acceptance of the strategy interface.** Repeat the missing-dependency exercise with `PlanExecuteRepairAgent` in a fresh copy of the same failing environment. Change only the two strategy fields shown [above](#agent-strategies). Keep the provider, model, prompt, tools, approval policy, step budget and target fixed. Check the resolved alias and constructor settings, observe one request per case, reopen an approval and confirm one execution. Inspect the saved plan item across the pause. Force a different failure on the rerun and check that the next choice uses the new evidence. Neither strategy may change the original target's evaluation rules.

**Acceptance of the existing loop.** Run the following checks with one repair session and inspect the execution order, saved step records and target results.

| Check                             | Expected evidence                                                                                                                                                                                                                                   |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Append exactly one case           | Start with case 1. After its result is saved, the same iteration reaches case 2 once. Their IDs and output directories differ. Both share the context. Case 1's snapshot remains unchanged.                                                         |
| Pause in the terminal             | Case 3 leaves three saved steps and 17 steps available. Waiting consumes none. A valid approval starts the next call with case 4 alone.                                                                                                             |
| Reopen the process                | Exit at the same prompt and reopen `S01`. Before a reply there are no new cases or tool calls. After approval, verify one installation in case 4 and one rerun in case 5. Reopen the completed session and check that only the report is displayed. |
| Reach the last step               | With `max_steps: 1`, save exactly one case. A verified objective ends in `SUCCEEDED`. An unresolved task ends in `BUDGET_EXHAUSTED`. No second case is created.                                                                                     |
| Interrupt a write or fail scoring | Preserve the available tool evidence. Check the target before resuming an uncertain write. A missing score cannot trigger another installation.                                                                                                     |
| Run an ordinary job               | Run the same `-f` job before and after the change. Compare algorithm combinations, dataset preparation, metric names, ranking and cleanup. No repair session should be created.                                                                     |

**Check the shared interfaces.** With the same result, compare the values produced by `BaseStore.build_record()` for `Rank` and `TestResultStore` [9]. Verify that updating case 2 cannot alter the stored row for case 1. Confirm that an unregistered tool is denied, that an inactive inventory entry cannot run dynamic checks, and that an approval for a changed patch is rejected. Check the signed-off command or patch against the recorded effect.

**Packaging check.** Extend `setup.py` to include the example's YAML, strategies and prompts together with the shared core modules [19]. Install the proposed repair extra and test the wheel outside the checkout. Resolve bundled paths from installed resources and the target from its selected repository. Ordinary `-f` runs must work without the optional model provider dependencies.

## Roadmap

**First working demonstration (week 4).** Start the installed agent with `ianvs -a` and give it a failing Simple QA job. With a real model service, show the diagnosis, refuse the proposed installation and confirm that the target is unchanged. From the same initial state, approve the repair in a separate session. Open both reports and show the fresh Simple QA result for the approved run.

### Phase 1 (Weeks 1-3)

- Package the reference example, add the CLI entry and connect `AgentLoop` to the registered agent, provider and trusted read tools. Check that the existing list iteration visits each appended case exactly once.
- Demonstrate diagnosis of a host import failure and a target YAML failure before case creation. Inspect the step records in the Local Test Report.

### Phase 2 (Weeks 4-6)

- Connect approval, pause and resume, the working copy, CI checks and the target rerun. Demonstrate dependency, YAML and example-source repairs with a real model.
- Test a refusal, a second failure and the decision to preserve or investigate a sandbox OOM.

### Phase 3 (Weeks 7-12)

- Test interruptions around approved writes, the installed wheel, ordinary-job compatibility and independent verification on the host and in the sandbox.
- Reopen the Local Test Report and trace each step, approval and target outcome to the original evidence.

## References

[1] KubeEdge-Ianvs, [Architecture and definitions of objects](https://ianvs.readthedocs.io/en/latest/distributed-synergy-ai-benchmarking.html).

[2] KubeEdge-Ianvs, [Simple QA example and job configuration at the tested revision](https://github.com/kubeedge/ianvs/tree/b9cf9e6814b3233169a40ac24abae5a04070b395/examples/llm_simple_qa).

[3] KubeEdge-Ianvs, [Simple QA model implementation at the tested revision](https://github.com/kubeedge/ianvs/blob/b9cf9e6814b3233169a40ac24abae5a04070b395/examples/llm_simple_qa/testalgorithms/gen/basemodel.py#L61-L76).

[4] KubeEdge-Ianvs, [Example inventory loader](https://github.com/kubeedge/ianvs/blob/844d19c286753f0e81098ef1d474247bd171f4d6/.github/workflows/validator/services/inventory_loader.py#L165-L167).

[5] KubeEdge-Ianvs, [Curb-detection example restoration, PR #1026](https://github.com/kubeedge/ianvs/pull/1026), and [CI smoke run](https://github.com/kubeedge/ianvs/actions/runs/44492266425/job/135450743184).

[6] KubeEdge-Ianvs, [Example validation runner and dynamic check sequence](https://github.com/kubeedge/ianvs/blob/c4c3a9fdf1cac711e953af4f9ac13c75e3666628/.github/workflows/validator/validation_runner.py#L197-L244).

[7] KubeEdge-Ianvs, [Simulation Sandbox implementation, PR #1041](https://github.com/kubeedge/ianvs/pull/1041), and [the contributor’s curb-detection sandbox run](https://github.com/kubeedge/ianvs/issues/348#issuecomment-5646272094).

[8] KubeEdge-Ianvs, [Simulation environment and sandbox configuration](https://github.com/kubeedge/ianvs/blob/c4c3a9fdf1cac711e953af4f9ac13c75e3666628/docs/guides/how-to-build-simulation-env.md#L129-L168).

[9] KubeEdge-Ianvs, [Rank fields, hyperparameters and result rows](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/storymanager/rank/rank.py#L115-L181).

[10] KubeEdge-Ianvs, [Test Case execution and metric calculation](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/testcase/testcase.py#L54-L119).

[11] KubeEdge-Ianvs, [Test Case Controller, host and sandbox failure handling](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/testcasecontroller.py#L35-L86).

[12] KubeEdge-Ianvs, [Image selection and the requirements used by the image builder](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/simulationcontroller/simulation_job_administrator.py#L199-L227).

[13] KubeEdge-Ianvs, [Sandbox example with three modes](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/tests/simulation/sandbox_example/testalgorithms/algorithm.yaml) and [the intentional memory allocation in the classifier](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/tests/simulation/sandbox_example/testalgorithms/basemodel.py#L22-L30).

[14] KubeEdge-Ianvs, [Output collection, cleanup and termination classification](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/simulationcontroller/simulation_controller.py#L264-L325).

[15] KubeEdge-Ianvs, [Kubernetes Job construction and submission](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/simulationcontroller/simulation_job_administrator.py#L297-L360).

[16] Kubernetes, [Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/) and [Job controller and kubelet responsibilities](https://kubernetes.io/docs/concepts/architecture/).

[17] KubeEdge-Ianvs, [Rebuilding and running the selected case in the container](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/simulationcontroller/runner.py#L92-L117).

[18] KubeEdge-Ianvs, [Loading a registered module](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/algorithm/module/module.py#L123-L138) and [the single-task workflow](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/algorithm/paradigm/singletask_learning/singletask_learning.py#L58-L136).

[19] KubeEdge-Ianvs, [Current CLI parser](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/cmd/benchmarking.py#L26-L59) and [package discovery and command entry](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/setup.py#L93-L107).

[20] KubeEdge-Ianvs, [Simple QA dependencies](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/examples/llm_simple_qa/requirements.txt) and [model imports](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/examples/llm_simple_qa/testalgorithms/gen/basemodel.py).

[21] KubeEdge-Ianvs, [ParadigmBase and its module initialization](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/algorithm/paradigm/base.py#L28-L78).

[22] KubeEdge-Ianvs, [Job startup and controller calls](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/cmd/obj/benchmarkingjob.py#L81-L115) and [environment parsing and dataset preparation](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testenvmanager/testenv/testenv.py#L62-L80).

[23] KubeEdge-Ianvs, [Case construction, iteration and expansion of algorithm combinations](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/testcasecontroller.py#L35-L111).

[24] KubeEdge-Ianvs, [Case identity and environment arguments](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/testcase/testcase.py#L38-L75) and [paradigm construction](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/algorithm/algorithm.py#L88-L114).

[25] Python documentation, [Common sequence operations and iteration over mutable sequences](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations).

[26] KubeEdge-Ianvs, [Algorithm module combinations](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/algorithm/algorithm.py#L159-L193) and [module parameters and external parameter files](https://github.com/kubeedge/ianvs/blob/9318c825afefcbfef83eb70f3be4097612eaff82/core/testcasecontroller/algorithm/module/module.py#L151-L199).

[27] Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://react-lm.github.io/).

[28] LangChain, [Plan-and-Execute Agents](https://www.langchain.com/blog/planning-agents).
