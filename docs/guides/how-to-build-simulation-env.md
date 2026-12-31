# How to build simulation env

Ianvs can build an edge-cloud cluster on one host, with Kubernetes, KubeEdge and Sedna, and run each test case as a Kubernetes Job on a simulated edge node, with the memory, CPU and network of an edge device. Next to the algorithm metrics, the leaderboard then shows system metrics such as run time, CPU, memory and network use.

## Quick start

You need:

- a Linux host, or WSL 2 on Windows (see below);
- Docker, with its daemon running, and [kind](https://kind.sigs.k8s.io/docs/user/quick-start/);
- at least 4 CPU cores and 4 GB of available memory for the cluster, plus what your test cases need;
- network access to Docker Hub, GitHub and PyPI.

Install Ianvs with the [installation guide](how-to-install-ianvs.md), but in editable mode: as its last step, run this in the Ianvs root instead of `python setup.py install`:

```shell
python -m pip install -e .
```

The sandbox image is built from the Ianvs source tree (`core`, `requirements.txt` and `resources/third_party`), and a regular install copies only the Python packages. A job with a prebuilt `image` in its `sandbox_profile` runs with either install.

Then run the example from the Ianvs root:

```shell
ianvs -f tests/simulation/sandbox_example/benchmarkingjob.yaml
```

Ianvs builds the cluster (about 4 minutes), builds the sandbox image, runs three small test cases as Jobs on the edge node (one finishes, one is killed for exceeding its 1 GiB memory limit, one raises an error), ranks the one that finished, and removes the cluster.

### On Windows with WSL 2

Run Ianvs inside a WSL 2 distribution such as Ubuntu 24.04, with Docker Desktop's WSL integration enabled for it. WSL 2 gets half of the host memory by default. To give it a fixed share and leave enough for Windows, set it in `%UserProfile%\.wslconfig`, for example on a 16 GB laptop:

```ini
[wsl2]
memory=10GB
processors=4
swap=4GB
```

Then run `wsl --shutdown` and start the distribution again.

## The simulation controller

![Ianvs Simulation Sandbox: architecture overview](../proposals/simulation/sandbox-engine/images/Ianvs_Sandbox_Simulation_Architecture_Overview.png)

The `simulation controller` has three parts:

- The `Simulation System Administrator`
  1. parses the `simulation` config;
  2. checks the host: Docker, kind, memory and CPU;
  3. builds the simulation cluster with Sedna's all-in-one installer: kind for the Kubernetes nodes, KubeEdge for the edge nodes, and Sedna;
  4. removes the cluster when the job ends.
- The `Simulation Job Administrator`
  1. builds the image the test cases run in, and loads it into the node;
  2. generates the Kubernetes Job of each test case, with the limits of the simulated device;
  3. runs the Job on the node and deletes it afterwards;
  4. collects the result from the pod's termination message, and copies the outputs back to the host.
- The `System Metrics Profiler` samples the pod's cgroup and network from the node while the test case runs.

## Building the simulation cluster

### 1. Prepare the `benchmarkingJob.yaml` file

A benchmarking job looks like this:

```yaml
benchmarkingjob:
  # job name of benchmarking; string type;
  name: "benchmarkingjob"

  # the url address of job workspace that will reserve the output of tests; string type;
  # default value: "./workspace"
  workspace: "./workspace"

  # the url address of test environment configuration file; string type;
  # the file format supports yaml/yml;
  testenv: "./examples/pcb-aoi/singletask_learning_bench/fault_detection/testenv/testenv.yaml"

  # the configuration of test object
  test_object:
    ...

  # the configuration of ranking leaderboard
  rank:
    ...
```

Add a `simulation` block to build a cluster for it:

```yaml
benchmarkingjob:
  ...

  simulation:
    cloud_number: 1
    edge_number: 2
    cluster_name: "ianvs-simulation"
    kubeedge_version: "v1.21.0"
    sedna_version: "v0.7.0"
```

Related parameters and explanations are as follows:

- `cloud_number` : int, number of the cloud worker (0-2).
- `edge_number` : int, number of the edge nodes (0-3).
- `cluster_name` : string, name of the simulation cluster; must not be empty if given.
- `kubeedge_version` : string, version of kubeedge; default v1.21.0. The Sedna all-in-one node image (`kubeedge/sedna-allinone-node:v1.30.0`, Kubernetes v1.30) bundles `keadm` v1.21.0, so another version needs a node image built for it; Ianvs warns when another version is set. `latest` is rejected, since the newest KubeEdge needs a newer node image.
- `sedna_version` : string, version of sedna; default v0.7.0, the newest Sedna release, tested with KubeEdge v1.21.0. `latest` lets the installer pick the newest release at build time.

Ianvs downloads the Sedna all-in-one installer from Sedna's `main` branch. To use another installer, for example of a Sedna pull request being tested, set the `SEDNA_INSTALL_URL` environment variable to its URL.

Invalid values (booleans, negative or out-of-range node counts, empty names, non-string versions) are rejected when the config is parsed. Unknown keys are ignored with a warning. The simulation environment is torn down automatically when the job ends, even if it fails.

The simulation requires a Linux host with Docker and kind installed. Ianvs does not install them; it stops with a clear error if they are missing.

If building the environment fails, Ianvs removes the partially built cluster before reporting the error. If one test case fails, the results of the test cases that completed are still ranked; the job stops with an error only when every test case fails.

### 2. Run the benchmarkingJob

Attach the `benchmarkingJob.yaml` when running the `ianvs` command as usual: `ianvs -f /somepath/benchmarkingJob.yaml`.

The `Simulation System Administrator` first checks the host:

1. Whether `docker` is installed and its daemon is reachable. If not, Ianvs stops with an error that links to the Docker installation guide.
2. Whether `kind` is installed and `kind version` runs. If not, Ianvs stops with an error that links to the kind quick start.
3. Whether at least 4 GB of memory is available. Ianvs reads `MemAvailable` from `/proc/meminfo` (falling back to `MemFree`), and inside a container it also applies the container's memory limit (cgroup).
4. Whether at least 4 CPU cores are available. Ianvs counts the cores it is allowed to use, and inside a container it also applies the container's CPU limit (cgroup), so the check reflects what the simulation can really use.

Then it builds the cluster. A run with one cloud worker and one edge node prints, among the installer's output (your timestamps will differ):

```shell
[2026-11-19 15:46:26,913] simulation_system_admin.py(54) [INFO] - check docker successful
[2026-11-19 15:46:26,922] simulation_system_admin.py(71) [INFO] - check Kind successful
[2026-11-19 15:46:26,922] simulation_system_admin.py(141) [INFO] - check memory successful
[2026-11-19 15:46:26,923] simulation_system_admin.py(170) [INFO] - check cpu successful
...
NAME                  READY   STATUS    RESTARTS   AGE
gm-749fcfc594-swfgn   1/1     Running   0          45s
kb-565cfb996c-xdmm7   1/1     Running   0          46s
lc-6sml4              1/1     Running   0          45s
lc-hl285              1/1     Running   0          45s
lc-jpf4s              1/1     Running   0          45s
Sedna is running:
See GM status: kubectl -n sedna get deploy
See LC status: kubectl -n sedna get ds lc
See Pod status: kubectl -n sedna get pod
[I1119 15:49:17.268] Mini Sedna is created successfully
[2026-11-19 15:49:17,269] simulation_system_admin.py(230) [INFO] - Congratulation! The simulation enviroment build successful!
```

The cluster has a control plane, the cloud workers and the edge nodes, each a container on the host. With only a `simulation` block, the test cases still run on the host; the next section runs them in the cluster.

## Running the test cases in the simulation cluster

Add a `sandbox_profile` to run each test case as a Kubernetes Job in the simulation cluster, with the memory and CPU limits of an edge device:

```yaml
benchmarkingjob:
  ...
  simulation:
    cloud_number: 1
    edge_number: 1
    cluster_name: "ianvs-sandbox"

  sandbox_profile:
    enabled: true
    # optional, all keys below
    image: ""                          # a prebuilt image; empty builds one
    base_image: "python:3.9-slim"      # base of the built image
    requirements: ["./examples/my-example/requirements.txt"]   # requirement files or local .whl files
    pip_extra_index_url: ""            # another package index for the requirements
    data_paths: ["./dataset/extra"]    # paths the algorithm reads besides those in its configs
    timeout: 3600                      # seconds per test case
    system_metrics: "all"              # or a list, e.g. ["peak_memory_mb", "wall_time_s"]

  # optional; overrides the defaults field by field
  device_simulation:
    max_memory_mb: 2048
    max_cpu_cores: 2
    network_bandwidth_mbps: 50         # default 100
    network_latency_ms: 20             # added round-trip delay; default 0
```

A `sandbox_profile` needs a `simulation` block, and `device_simulation` needs a `sandbox_profile`. Invalid values are rejected when the config is parsed.

The three blocks can also live in a file of their own, a sandbox config file, which `-s` adds to the job. Its blocks replace the job's blocks of the same name, and the job's own files stay unchanged, so an example runs in the sandbox as it is:

```shell
ianvs -f examples/pcb-aoi/singletask_learning_bench/fault_detection/benchmarkingjob.yaml \
      -s tests/simulation/pcb_aoi/sandbox.yaml
```

A sandbox config file holds the blocks written as in the job above, without the `benchmarkingjob:` level: a `sandbox_profile` block, a `simulation` block unless the job has its own (an example's job has none), and, optionally, a `device_simulation` block. Only `sandbox_profile` depends on the example, through what it installs (`image` or `requirements`) and its `data_paths`; `simulation` can be the same for every example, and `device_simulation` is the device to emulate, so one example can run as different devices with different sandbox config files.

How a test case runs:

1. Before the first test case, the `Simulation Job Administrator` builds the image from the Ianvs `core`, `requirements.txt`, the newest Sedna wheel in `resources/third_party` and the `requirements` entries (requirement files or local `.whl` files). A local wheel is installed without the dependencies it declares, as examples install their algorithm wheels on the host; list what it needs in a requirements file. On a Debian-based `base_image`, such as the default, the image also has the system libraries of `opencv-python` (`libgl1` and `libglib2.0-0`), which slim images leave out, so an example's own requirements work as they are. The image is tagged by the digest of those files, so an unchanged image is not rebuilt. The image is imported straight into the node's containerd, so no registry is needed.
2. The test cases run on an edge node if the cluster has one, else on a cloud worker, else on the control plane.
3. The files a test case reads (its test environment and algorithm configs, the paths they reference, and `data_paths`) are copied onto the node and mounted at the same absolute paths. They are copied once per run and shared by the test cases, so a large dataset is not copied again for each test case. The Job runs from the host's working directory, so relative paths in the configs resolve as they do on the host.
4. The Job's memory and CPU limits come from `device_simulation`, or else from the paradigm's defaults:

   | Paradigm | Memory (MiB) | CPU cores |
   |---|---|---|
   | singletasklearning | 1024 | 1 |
   | incrementallearning | 1536 | 2 |
   | lifelonglearning | 3072 | 2 |
   | federatedlearning | 2048 | 4 |
   | federatedclassincrementallearning | 2560 | 4 |
   | jointinference | 4096 | 2 |
   | multiedgeinference | 2048 | 2 |

   Swap is turned off for the node's pods, so a test case over its memory limit is OOM-killed instead of swapping. As on a Linux device, `/dev/shm` is memory-backed, holds up to half of the memory limit and counts against it; PyTorch data loader workers, for example, pass their batches through it.
5. The pods of an edge node can reach outside the cluster, as on a real edge device, for example to download pretrained weights when a test case starts. The Job's network is shaped with `tc`/`netem` before the test case starts: `network_bandwidth_mbps` in both directions, and `network_latency_ms` added to every round trip. The defaults are 100 Mbit/s and 0 ms.
6. While the Job runs, the `System Metrics Profiler` samples the pod's cgroup on its node (memory, CPU, disk I/O), its network traffic and the size of its output directory. Nothing runs inside the test case.
7. The pod reports its metrics in its termination message, which the node reports to the API server. Pods on KubeEdge edge nodes cannot reach the API server themselves, so they cannot write the result to a ConfigMap. The test case's output directory is copied back to the host workspace, together with `sandbox_result.json` and the pod's log, `sandbox.log`.

A test case that fails in the sandbox fails alone, as on the host. It is reported as `OOM_FAILURE` (it exceeded its memory limit), `EXEC_FAILURE` (it raised an error, with the error in the log) or `TIMEOUT`, and it is still ranked: the leaderboard has a `status` column, and a failed test case has a row with its status and the system metrics measured before it failed. A failed test case also keeps what it wrote before it failed, its `sandbox.log`, and a `sandbox_result.json` with its status, error and system metrics.

Tips for the image:

- Use a `base_image` with the Python version the example is tested on, for example `python:3.8-slim`.
- On Linux, `pip install torch` brings the CUDA libraries (about 2 GB), which the sandbox cannot use. Set `pip_extra_index_url: "https://download.pytorch.org/whl/cpu"`, and the example's own requirements install the CPU-only builds of `torch` and `torchvision`, as in `tests/simulation/curb_detection/sandbox.yaml`.

### System metrics

The system metrics of each test case are merged into its results, after the test environment's own metrics. `all_rank.csv` has all of them; list the ones you want in `selected_rank.csv` under `rank.selected_dataitem.metrics`, as with any other metric. Do not list them under the test environment's `metrics`. An example run with a sandbox config file keeps its own `rank` settings, so its system metrics are in `all_rank.csv`.

| Metric | Meaning | Unit |
|---|---|---|
| `wall_time_s` | how long the test case ran | seconds |
| `cpu_utilization_avg` / `cpu_utilization_max` | how busy its CPU quota was, on average and in the busiest sampling interval | fraction 0–1 of `max_cpu_cores` |
| `cpu_cores_used_avg` | the average number of cores in use | cores |
| `peak_memory_mb` | the most memory it used at any moment (the kernel's `memory.peak`) | MB |
| `memory_utilization_avg` | its average memory, as a share of `max_memory_mb` | fraction 0–1 |
| `oom_failure` | whether it was killed for exceeding its memory limit | true / false |
| `disk_read_bytes` / `disk_write_bytes` | data read from and written to disk (page-cache hits are not counted) | bytes |
| `disk_read_mb_s_avg` / `disk_write_mb_s_avg` | average disk read and write speed | MB/s |
| `disk_usage_peak_mb` | the largest size its output directory reached | MB |
| `model_artifact_size_mb` | the size of the model files it saved | MB |
| `network_bandwidth_mbps_avg` / `network_bandwidth_mbps_peak` | traffic into and out of its pod, on average and in the busiest sampling interval | Mbit/s |
| `network_latency_ms` / `network_profile` | the emulated delay, and a label of the network condition, e.g. `50mbps-20ms` | ms / text |
| `gpu_*` | GPU utilization, memory, power and energy | `N/A`: the simulation cluster has no GPUs |

MB means 2^20 bytes. Samples are taken every 2 seconds, so the averages of a test case that runs only a few seconds rest on few samples; `peak_memory_mb` comes from the kernel and misses no spike. For a glossary of the terms and a worked example of every metric, see §6.4 of the [Simulation Sandbox proposal](../proposals/simulation/sandbox-engine/sandbox-engine.md#64-system-metrics-in-reports).

## Examples that run in the sandbox

These examples run in the sandbox unchanged, with their own job, test environment and algorithm, and a sandbox config file:

| Paradigm | Example | Sandbox config | Notes |
|---|---|---|---|
| Single-task learning | `examples/pcb-aoi/singletask_learning_bench/fault_detection` (FPN) | `tests/simulation/pcb_aoi/sandbox.yaml` | the [PCB-AoI dataset](https://www.kaggle.com/datasets/kubeedgeianvs/pcb-aoi) in `./dataset` and the FPN model in `./initial_model/model.zip`, which the example's configs read; a prebuilt image with TensorFlow 1.14, built from the Dockerfile next to the sandbox config: the FPN model's wheel installs its dependencies only on Python 3.6, and its folder must be on `PYTHONPATH`, which a built image does not set |
| Lifelong learning | `examples/cityscapes-synthia/lifelong_learning_bench/curb-detection` (RFNet) | `tests/simulation/curb_detection/sandbox.yaml` | the example's own `requirements.txt`, with CPU-only PyTorch; the dataset in `/ianvs/dataset/curb-detection`, as the example's README describes; for a quick check, the example's smoke dataset made by its `scripts/02_prepare_dataset.py --smoke --dataset-root /ianvs/dataset/curb-detection` |

Run one from the Ianvs root with its own job and its sandbox config, for example:

```shell
ianvs -f examples/cityscapes-synthia/lifelong_learning_bench/curb-detection/benchmarkingjob.yaml \
      -s tests/simulation/curb_detection/sandbox.yaml
```

The sandbox example of the quick start, `tests/simulation/sandbox_example/benchmarkingjob.yaml`, has the blocks in its own job: a threshold classifier in three test cases, of which one finishes, one exceeds its memory and one raises an error. It runs in a few minutes and has no dataset to download.

As of November 2026, the examples of the other paradigms do not run in the sandbox: the incremental learning, federated learning and federated class-incremental learning examples on CIFAR-100 and PCB-AoI fail on the host too, and the joint inference and multi-edge inference examples, like the federated LLM one, need a GPU, which the simulation cluster does not have, or cloud LLM API keys. Issue [#194](https://github.com/kubeedge/ianvs/issues/194) tracks every example: whether it runs on the host and in the sandbox, and what blocks it.

### Validating another example

An example can run in the sandbox once it runs on the host and its needs fit the simulated device. To try one, for example after restoring it:

1. Run the example on the host first, as its README describes.
2. Write a sandbox config file for it with the `simulation`, `sandbox_profile` and `device_simulation` blocks, as the sandbox configs in the table above do. List the example's own requirements file in `sandbox_profile` `requirements` (with `pip_extra_index_url` for CPU-only PyTorch, if it uses PyTorch), and the paths it reads that its configs do not reference in `data_paths`.
3. Run the example's own job with it: `ianvs -f examples/<example>/benchmarkingjob.yaml -s <sandbox config>`. If a test case fails, its status and its `sandbox.log` say why; the [Troubleshooting](#troubleshooting) table lists the usual causes. If the example runs on the host but fails in the sandbox for a reason the table does not explain, the cause can be in the sandbox: open an issue with the log.
4. Record the result in [#194](https://github.com/kubeedge/ianvs/issues/194).

## Troubleshooting

| Message or symptom | Cause | What to do |
|---|---|---|
| `docker is not installed; install it from https://docs.docker.com/get-docker/` | Docker is not on the host. | Install Docker, then run Ianvs again. |
| `docker is installed but the daemon is not reachable; is it running?` | The Docker daemon is stopped, or your user cannot access it. | Start the daemon (for example `sudo systemctl start docker`, or Docker Desktop with WSL integration) and make sure your user may run `docker version`. |
| `kind is not installed; install it from https://kind.sigs.k8s.io/docs/user/quick-start/` | kind is not on the host. | Install kind, then run Ianvs again. |
| `cannot build the sandbox image: ... not found in ...` | Ianvs runs from a regular install, which does not have the files the image is built from. | Run `python -m pip install -e .` in the Ianvs root, or set a prebuilt `image` in `sandbox_profile`. |
| `sandbox requirements file ... not found` | A path in the `requirements` of `sandbox_profile` is wrong. | Correct the path. A relative path starts from the directory Ianvs runs in, not from the config file. |
| `failed to download the installer from ...` | The Sedna all-in-one installer could not be downloaded. | Check the host's network access to `raw.githubusercontent.com`; building the environment needs a network connection. |
| `cannot read host memory info (simulation requires a Linux host)` | Ianvs is not running on Linux. | Run the simulation on a Linux host, or in WSL 2 on Windows. |
| `The current free memory is insufficient ...` or `The number of cpus is insufficient ...` | The host, or the container Ianvs runs in, has less than 4 GB of available memory or fewer than 4 CPU cores. | Free memory, raise the container's limits, or use a larger host. The message shows the current and required values. |
| Windows becomes slow while the cluster runs | WSL 2 takes memory that Windows needs. | Limit WSL 2 in `.wslconfig` (see [On Windows with WSL 2](#on-windows-with-wsl-2)). |
| The build fails while pulling `kubeedge/sedna-allinone-node:v1.30.0` | The node image is not available from Docker Hub. | Build it locally with Sedna's `scripts/installation/build-allinone-image.sh` (about 2 minutes), then run Ianvs again. |
| The edge nodes fail to join with a `kubeedge_version` other than v1.21.0 | The node image's `keadm` is built for KubeEdge v1.21.0. | Use the default `v1.21.0`, or a node image built for your version. |
| A test case fails with `OOM_FAILURE` | It needed more memory than its limit in the sandbox. | Raise `device_simulation` `max_memory_mb`, or reduce what the test case loads. |
| A test case fails with `EXEC_FAILURE` and `No module named ...` | A package the algorithm needs is not in the sandbox image. | List the example's requirements file, or its local wheel, in `sandbox_profile` `requirements`. |
| A test case fails with `EXEC_FAILURE` and `libGL.so.1: cannot open shared object file` | `opencv-python` needs `libGL`. The built image has it on a Debian-based `base_image`; a prebuilt `image` or another base image may not. | Install `libgl1` and `libglib2.0-0` in the image, or use `opencv-python-headless`. |
| A test case fails with `EXEC_FAILURE` and a missing file | The algorithm reads a path that none of its configs reference. | Add the path to `sandbox_profile` `data_paths`. |
| A test case fails with `EXEC_FAILURE` and a CUDA error | The algorithm needs a GPU; the simulation cluster has none. | Run it on the host, or on a CPU code path if the example has one. |
| `pods of ... cannot reach outside the cluster` | The edge node could not set up NAT for its pods. | Test cases that download a model or a dataset will fail; check that the node image has `iptables`, as the Sedna all-in-one node image does. |
| A test case fails with `TIMEOUT` | It ran longer than `sandbox_profile` `timeout`. | Raise `timeout`. |
| `EXEC_FAILURE: network emulation could not be applied: ...` | `tc` could not shape the pod's network on its node. | Check that the node image has `tc` (iproute2) and that the node container is privileged, as the Sedna all-in-one nodes are. |
| `sandbox_profile system_metrics: unknown metrics [...]` | A name in `system_metrics` is not a system metric. | Use `"all"` or names from the System metrics table. |
| `sandbox config file(...) has unknown blocks [...]` | The file given with `-s` has a block other than `simulation`, `sandbox_profile` and `device_simulation`. | Leave the other blocks, such as `testenv`, in the job; the sandbox config file holds only the sandbox blocks. |
