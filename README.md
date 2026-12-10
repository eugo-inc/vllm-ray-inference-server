# vLLM + Ray Serve inference server: a community GitOps pattern by [Eugo](https://eugo.io/)

This [Validated Pattern](https://validatedpatterns.io/) deploys an OpenAI-compatible LLM server on Red Hat®
OpenShift® through Red Hat OpenShift GitOps. The server is a single pod that runs Ray Serve LLM with the vLLM engine. The cluster builds
its image from this repository, using stock packages only: PyPI wheels on NVIDIA's CUDA UBI 9 image. The pattern
also deploys the pieces the server needs: Node Feature Discovery and the NVIDIA GPU Operator (or uses the cluster's
own), and Vault with External Secrets for an optional Hugging Face token. It adds a small JupyterLab whose notebook
times the server.

**Community sandbox pattern by Eugo — not produced, supported or validated by Red Hat.**

To work with Eugo, visit [eugo.io](https://eugo.io/) or write to [info@eugo.io](mailto:info@eugo.io).

Eugo, which maintains this pattern, runs an HPC platform that rebuilds open-source native and Python packages,
PyTorch and vLLM among them, from source. This pattern does not use it: it installs stock packages only. More at
[eugo.io](https://eugo.io/). One of those stock packages is Eugo's own: the image comparison takes its sign test,
Holm's correction and fewest rounds from [pairbench](https://github.com/eugo-inc/pairbench), Eugo's open-source
benchmarking tool (Apache-2.0), installed unmodified from PyPI into the notebook image and the comparison's runner; the
server image has none of it.

**The problem it solves.** This pattern complements Red Hat's AI products, such as Red Hat OpenShift AI. It is a
small, community-maintained reference point: stock vLLM on Ray Serve, built from known versions and measured the same
way each time, so you can see what the upstream stack does on your GPU. It needs no OpenShift AI subscription.

- **One repository.** Your fork describes the GPU enablement (Node Feature Discovery and the NVIDIA GPU Operator, or
  the cluster's own), the server, its model cache, Vault and External Secrets for an optional Hugging Face token,
  and a timing notebook.
  You run `./pattern.sh make install` once. After that, Argo CD syncs each commit on your branch, with two limits:
  it does not delete objects that a commit removes, and it does not change the image of the running server or
  notebook. Images come from builds in the cluster. A rebuild job checks your branch every 10 minutes. It starts a
  build when the server's or the notebook's folder changed and no build of that image is already running. It does
  not retry a failed build.
- **Pinned where it can be.** Every Python package is locked by hash and installed from wheels only. The server has
  one lock per CPU architecture; the notebook has one lock for both. The server's and the notebook's base images are
  pinned by digest, and the default model by its Hugging Face commit. Some things are not pinned, among them the system packages that `dnf`
  adds to the server image, the operator versions (the pattern's own operator subscriptions follow stable channels and update automatically) and the patch versions
  of the Validated Patterns charts. So two builds from one commit install the same Python packages, but their
  system packages can differ.
- **Measured.** The notebook times the server in your cluster: pod start to Ready, time to first token,
  single-stream decode speed, and total tokens per second at 1, 8 and 32 concurrent requests. The prompts are
  chosen from a fixed seed, and every request uses temperature 0 and a fixed number of output tokens. Results are in
  seconds and tokens per second. Start to Ready is in whole seconds and can trail the server by up to about 2
  seconds.
- **Separate from OpenShift AI.** The server is one pod in a plain Deployment, running Ray Serve LLM with the vLLM
  engine from PyPI (Ray 2.60.0, vLLM 0.29.0, PyTorch 2.13.0) on NVIDIA's CUDA 13.0.3 UBI 9 image. It uses no
  KServe, no KubeRay and no Red Hat AI Inference image: the chart has no KServe `InferenceService` or
  `ServingRuntime`.
- **Its own GPU operators, or the cluster's.** By default the pattern installs Node Feature Discovery and the NVIDIA
  GPU Operator itself, with its own OperatorGroups and settings, so it needs a cluster that runs neither. On a cluster
  that already runs both, such as an OpenShift AI GPU cluster, set `global.gpuOperators: reuse`: the pattern then
  uses those and changes nothing of them
  ([Reuse the cluster's GPU operators](#reuse-the-clusters-gpu-operators)). Reuse has run on one test cluster so
  far, and the pattern has not been tried on a cluster that runs OpenShift AI.

> [!WARNING]
> **Cost.** On AWS, the default install creates **one billable GPU instance: `g6.2xlarge` with one NVIDIA L4**.
> AWS bills it for as long as it runs.
>
> - To stop that, set `global.gpuMachineSet: none` in `values-global.yaml` in your fork, and push the change,
>   before you install.
> - Off AWS, nothing is created.
> - Uninstalling does not delete the GPU machine; see [Uninstall](#uninstall).

- [Architecture](#architecture)
- [What is in the stock stack](#what-is-in-the-stock-stack)
- [Prerequisites](#prerequisites)
- [Quick start](#quick-start)
- [What to expect on the first install](#what-to-expect-on-the-first-install)
- [Using the API](#using-the-api)
- [The notebook](#the-notebook)
- [Compare two images](#compare-two-images)
- [Scale out](#scale-out)
- [Partner results: Eugo](#partner-results-eugo)
- [Changing the model](#changing-the-model)
- [Uninstall](#uninstall)
- [Support](#support)
- [License](#license)
- [Trademarks](#trademarks)
- [What this pattern was verified against](#what-this-pattern-was-verified-against)

Contributors and coding agents: read [AGENTS.md](AGENTS.md). It covers the repo layout, every deploy path, the rules
and troubleshooting.

## Architecture

```mermaid
flowchart TB
  fork["Your fork of this repository"]
  user(["You, in a browser"])

  subgraph ocp["OpenShift cluster"]
    vpo["Validated Patterns Operator"]
    argo["OpenShift GitOps: Argo CD instance vp-gitops"]
    cg["clustergroup app-of-apps, variant prod"]

    subgraph secrets["Secrets"]
      vault["HashiCorp Vault"]
      eso["External Secrets Operator"]
    end

    subgraph gpu["GPU enablement (or the cluster's own operators)"]
      nfd["Node Feature Discovery"]
      gpuop["NVIDIA GPU Operator"]
      ms["MachineSet job, AWS only: one g6.2xlarge with one NVIDIA L4"]
    end

    subgraph inference["Namespace vllm-inference"]
      bc["BuildConfig ray-serve-llm"]
      isr["ImageStream ray-serve-llm"]
      dep["Deployment ray-serve-llm: Ray head + Ray Serve + vLLM, one GPU"]
      pvc[("PVC ray-serve-llm-models")]
      svc["Service ray-serve-llm, port 8000"]
    end

    subgraph notebook["Namespace vllm-notebook"]
      nbbuild["BuildConfig and ImageStream notebook"]
      nb["Notebook pod: JupyterLab + oauth-proxy"]
      route["Route with OpenShift login"]
    end
  end

  fork -- "Git" --> argo
  vpo --> argo
  argo --> cg
  cg --> vault
  cg --> eso
  cg --> nfd
  cg --> gpuop
  cg --> ms
  cg --> bc
  cg --> nbbuild
  bc --> isr
  isr --> dep
  vault -- "hftoken" --> eso
  eso -- "Secret huggingface-secret" --> dep
  pvc -- "model weights at /models" --> dep
  svc --> dep
  nbbuild --> nb
  user --> route
  route --> nb
  nb -- "OpenAI-compatible HTTP" --> svc
```

- **The Validated Patterns Operator** installs OpenShift GitOps. It points Argo CD at your fork through the
  clustergroup chart, which creates every app listed in `variants/prod/values-prod.yaml` and in the override files
  it includes. The GPU operators and their apps are in `overrides/values-gpu-operators-install.yaml`, included only
  with `global.gpuOperators: install`.
- **The server pod** runs a Ray head, Ray Serve and vLLM. It reports Ready only after the model has loaded.
- **The notebook pod** serves JupyterLab behind the OpenShift oauth-proxy. Only users who may edit the
  `vllm-notebook` namespace (its editors and admins, and cluster admins) can open it. It talks to the server
  through the in-cluster Service.
- **The image comparison**, off by default, adds a Job in `vllm-notebook` that takes the server down and measures
  two server images in turn on its GPU, each against an identical copy of itself
  ([Compare two images](#compare-two-images)).
- **Scale out**, off by default, adds vLLM replicas inside the server pod (Ray Serve's autoscaler), whole server
  pods (Red Hat's Custom Metrics Autoscaler), or both ([Scale out](#scale-out)).

## What is in the stock stack

| Component | Version | Source |
|---|---|---|
| Ray (`ray[llm]`, Ray Serve LLM) | 2.60.0 | PyPI |
| vLLM | 0.29.0 (the version Ray 2.60.0 pins) | PyPI |
| PyTorch | 2.13.0, CUDA 13.0 wheels | PyPI |
| FlashInfer | 0.6.18 | PyPI |
| CUDA toolkit (`nvcc`, runtime) | 13.0.3 | the base image, plus the pip `cuda-toolkit` 13.0.3 pin |
| Python | 3.12 | UBI 9 packages |
| Base image | `nvcr.io/nvidia/cuda:13.0.3-devel-ubi9`, pinned by digest | NVIDIA, no login needed |
| Default model | `Qwen/Qwen2.5-0.5B-Instruct` at a pinned revision, served as `qwen2.5-0.5b-instruct` | Hugging Face, not gated |

- **Locks.** Python packages are installed from hash-locked files, one per CPU architecture
  (`inference-server/requirements-x86_64.lock` and `requirements-aarch64.lock`), with wheels only. A third lock,
  `requirements-pip.lock`, pins the pip that installs them.
- **Everything comes from PyPI.** No package index outside PyPI is used, so FlashInfer compiles its GPU kernels on
  the node when the server starts. The image does not include the patches Ray applies in its own `rayproject/ray-llm`
  images.
- **Telemetry is off.** Ray and vLLM usage statistics and request prompt logging are turned off.
- **Operators:**
  - Red Hat OpenShift GitOps;
  - the Validated Patterns Operator (community);
  - the Red Hat External Secrets Operator;
  - Node Feature Discovery and the NVIDIA GPU Operator (certified), with `global.gpuOperators: install`, the
    default; with `reuse`, the cluster's own.

  HashiCorp Vault comes from the Validated Patterns chart.

The notebook labels the server it times "Stock vLLM 0.29.0 · Ray 2.60.0 · PyTorch 2.13.0 from PyPI · Python 3.12 ·
NVIDIA CUDA 13.0.3 UBI 9 image".

GPU support: built for the GPU architectures in vLLM's release build list
([v0.29.0 release pipeline](https://github.com/vllm-project/vllm/blob/v0.29.0/.buildkite/release-pipeline.yaml));
on OpenShift we have tested only the NVIDIA L4 (see
[What this pattern was verified against](#what-this-pattern-was-verified-against)). CUDA 13 needs NVIDIA driver
version 580 or newer.

## Prerequisites

- OpenShift 4.18 or newer, and cluster-admin access.
- Node Feature Discovery and the NVIDIA GPU Operator, one of:
  - a cluster that runs neither (the default, `global.gpuOperators: install`). The pattern installs both itself,
    with its own OperatorGroups and settings, and would clash with existing installs of them.
  - a cluster that already runs both, such as an OpenShift AI GPU cluster, with `global.gpuOperators: reuse` set in
    your fork before you install. Their ClusterPolicy must provide what
    [Reuse the cluster's GPU operators](#reuse-the-clusters-gpu-operators) lists. This has run on one test
    cluster so far.

  The pattern has not been tried on a cluster that runs OpenShift AI.
- A StorageClass that provisions volumes dynamically, for the model cache.
- The internal image registry set to `Managed`: the cluster builds both images itself. It starts as `Removed` on
  bare metal and vSphere. To check:
  `oc get configs.imageregistry.operator.openshift.io cluster -o jsonpath='{.spec.managementState}'`
- A GPU node. On AWS the pattern creates one (see the cost note above), except on clusters installed into existing
  subnets, where the job cannot copy the subnet: set `gpuMachineSet: none` there and add the GPU node yourself.
  Elsewhere, add a node with an NVIDIA GPU that the NVIDIA GPU Operator supports.
- On your workstation:
  - podman 4.3 or newer;
  - git;
  - `oc`, logged in to the cluster;
  - if `KUBECONFIG` is set, it must point inside your home directory.
- Your own fork of this repository, with your branch pushed. Argo CD deploys from that fork, not from your disk.

### Reuse the cluster's GPU operators

Set `global.gpuOperators: reuse` in `values-global.yaml` in your fork, and push it, before you install. The install
then creates no namespace, OperatorGroup or Subscription for Node Feature Discovery or the NVIDIA GPU Operator, no
NodeFeatureDiscovery and no ClusterPolicy (it has no `nfd-config` or `nvidia-gpu-config` app), and it changes,
labels and deletes nothing of the operators the cluster already runs. It has run on one test cluster so far
("Where this has run" below). The rest of this section comes from the charts' renders and from NVIDIA's and Red
Hat's documentation.

What the cluster's installs must provide:

- Node Feature Discovery, running, with a NodeFeatureDiscovery that labels the GPU nodes. The GPU Operator finds
  them by those labels.
- The NVIDIA GPU Operator, with a ClusterPolicy in state `ready` whose driver is version 580 or newer (CUDA 13
  needs it), and that:
  - runs on the GPU nodes: its `spec.daemonsets.tolerations` must tolerate their taints. The node this pattern
    creates on AWS (`gpuMachineSet: create`) is tainted `nvidia.com/gpu=true:NoSchedule`;
  - labels them `nvidia.com/gpu.present=true`, which the server's node affinity asks for, and offers whole GPUs to
    pods as `nvidia.com/gpu`, which the server requests. MIG with the `mixed` strategy, or time-slicing with
    `renameByDefault: true`, offers other resource names, and the server pod then stays Pending;
  - for the image comparison's scale-out mode, runs NVIDIA's GPU feature discovery (`spec.gfd.enabled`): the
    comparison's runner reads its node labels (`nvidia.com/gpu.count`, `nvidia.com/gpu.replicas`) before a run, and
    refuses the run when no GPU node has them.
- For the image comparison's tokens per joule (`global.compare.energy.source: auto`, the default): the DCGM
  exporter on with its ServiceMonitor (`spec.dcgmExporter.enabled` and `spec.dcgmExporter.serviceMonitor.enabled`),
  the operator's namespace labeled `openshift.io/cluster-monitoring: "true"`, and a power sample every 2 seconds
  (`DCGM_EXPORTER_INTERVAL` `2000` in `spec.dcgmExporter.env`, and `spec.dcgmExporter.serviceMonitor.interval: 2s`).
  With `install` the pattern sets all of this itself; with `reuse` it sets none of it. At the exporter's default of
  30 seconds a 60-second load level gets about 2 power samples, fewer than the 10 it needs, so no level gets a
  tokens-per-joule figure and the tokens-per-joule primary case gets no verdict. Nothing checks this before a run:
  it shows only in each level's note, after the run has started. Set the interval, or set
  `global.compare.energy.source: none`.
- For two server pods on one GPU (keda mode on a node with one GPU), or the comparison's scale-out mode with
  `scaleOut.sharedGpu: true`: GPU time-slicing in the ClusterPolicy's `spec.devicePlugin.config`, with 2 shares and
  `renameByDefault: false` (NVIDIA's "Time-Slicing GPUs"). The pattern's own `timeSlicing` setting
  (`charts/all/nvidia-gpu-config/values.yaml`) works only with `install`; with `reuse`, `scripts/validate-values.sh`
  and `scripts/render-charts.sh` refuse it. The comparison's runner reads the GPU nodes' labels before a scale-out
  run and refuses one that cannot run.

On a cluster that already has a GPU node for the server, also set `global.gpuMachineSet: none`. With `create` the
install on AWS still adds a g6.2xlarge, which AWS bills by the hour and which may sit idle. The server tolerates only
taints whose key is `gpu.taintKey` in `charts/all/ray-serve-llm/values.yaml` (`nvidia.com/gpu` by default): if your
GPU nodes carry a taint with another key, set it there.

With `reuse` the pattern assumes no name for the ClusterPolicy, the NodeFeatureDiscovery or the operators'
namespaces. A few commands in this README and in AGENTS.md use `nvidia-gpu-operator`, the namespace NVIDIA's
OpenShift guide uses; use yours.

Any value other than `install` or `reuse`, or none, installs neither operator, and the server's app fails to render
with a message that names the setting; `scripts/validate-values.sh` refuses it too (a missing value with its own
message, which also names `global.gpuOperators`). Switching a running install is
not supported, and neither switch has been tried on a cluster. From `install` to `reuse` removes nothing, because
the apps sync without pruning: the pattern's operator Namespaces, OperatorGroups and Subscriptions stay but are no
longer updated, and its `nfd-config` and `nvidia-gpu-config` apps stay and keep applying its NodeFeatureDiscovery and
ClusterPolicy from Git, so the pattern's ClusterPolicy still follows your fork. Deleting those two apps deletes the
NodeFeatureDiscovery and the ClusterPolicy with them. From `reuse` to `install` adds a second copy of both operators
next to the cluster's.

**Where this has run.** Once, on November 23, 2026, on a new OpenShift 4.22.18 cluster on AWS (us-east-1). Before
the pattern, Node Feature Discovery 4.22.0 and the NVIDIA GPU Operator 26.7.3 came from OperatorHub, with the
NodeFeatureDiscovery and the ClusterPolicy from each operator's own example, plus what this section asks of the
ClusterPolicy: a toleration for the GPU taint, GPU feature discovery on, and the DCGM exporter sampling every 2
seconds with its ServiceMonitor. No time-slicing. The pattern was then installed with `reuse` and every other setting
at its default, so it added its own g6.2xlarge GPU node with one NVIDIA L4. All five Argo CD applications (the four
apps plus the clustergroup app) were Synced and Healthy, with no `nfd-config` or `nvidia-gpu-config` among them. The
ClusterPolicy was `ready` with driver 595.91.07, the GPU node offered one `nvidia.com/gpu`, and the server answered.
The cluster's ClusterPolicy, NodeFeatureDiscovery, Subscriptions, OperatorGroups and namespaces kept the same uid,
generation, spec and owners through the install and through an image comparison of 8 rounds on that GPU after it,
and no Argo CD application managed any of them. Every scored load level of that comparison got a tokens-per-joule
figure from the cluster's DCGM exporter, with 30 or 31 power samples each. Not run: a cluster that runs OpenShift AI,
GPU nodes the pattern did not create (`gpuMachineSet: none`, a taint key other than `nvidia.com/gpu`), time-slicing
or MIG in the cluster's ClusterPolicy (so keda mode and the comparison's scale-out mode), switching a running
install, and uninstalling.

## Quick start

1. Fork this repository on GitHub, then clone your fork:
   ```sh
   git clone https://github.com/<you>/vllm-ray-inference-server.git
   cd vllm-ray-inference-server
   ```
2. Edit `values-global.yaml`:
   - `global.gpuMachineSet`: `create` (one AWS g6.2xlarge) or `none`.
   - `global.gpuOperators`: `install` (the default) or `reuse`, on a cluster that already runs Node Feature
     Discovery and the NVIDIA GPU Operator ([Reuse the cluster's GPU operators](#reuse-the-clusters-gpu-operators)).
     If that cluster already has a GPU node for the server, set `global.gpuMachineSet: none` too.
   - `global.model.*`: optional.

   Commit and push:
   ```sh
   git commit -am "Configure my install"
   git push
   ```
3. Optional, needed only for a gated model: create your secrets file and put your Hugging Face token in `hftoken`.
   Keep this file out of git.
   ```sh
   mkdir -p ~/.config/validated-patterns
   cp values-secret.yaml.template \
      ~/.config/validated-patterns/values-secret-vllm-ray-inference-server.yaml
   ```
4. Log in and install:
   ```sh
   oc login --token=<token> --server=<api-url>
   ./pattern.sh make install
   ```
5. Watch it come up:
   ```sh
   oc get applications.argoproj.io -A
   oc get builds -n vllm-inference
   oc get pods -n vllm-inference -w
   ```

[AGENTS.md](AGENTS.md#how-to-deploy) also covers the web-console install, private forks, reloading secrets, and how
updates and image rebuilds work.

**Installed under the old name?** This pattern was named `rhvp-vllm-ray-inference-server` until November 2026,
and its namespaces were `rhvp-inference` and `rhvp-notebook`; they are now `vllm-inference` and `vllm-notebook`. An
install made under the old name keeps working. Merging the rename into its branch does not delete the old
namespaces: Argo CD builds and starts a second server and notebook in the new ones, and the old server keeps its
GPU, so with one GPU the new server waits until you delete the old namespaces. To move the install to the new name,
uninstall it first and merge the rename after:

1. Download any notebook work you want to keep.
2. Uninstall it with `PATTERN_NAME=rhvp-vllm-ray-inference-server ./pattern.sh make uninstall`.
3. Once the uninstall has finished, merge the rename into your branch, if you have not already, and push it. The
   uninstall has finished when the Pattern resource is gone and the operator has removed the apps:
   `oc get patterns -A` no longer lists `rhvp-vllm-ray-inference-server`, and `oc get applications.argoproj.io -A`
   lists none of its apps. The install in step 6 takes the pattern name from your clone and deploys from your fork,
   so it needs the rename in both. Merging only after the uninstall keeps the old install from syncing the rename
   and starting a second server. This order follows from the charts and the installer; it has not been tried on a
   cluster.
4. Check for the old namespaces and the old model's claim. Delete what is left; this deletes the downloaded model.
   ```sh
   oc get namespace rhvp-inference rhvp-notebook
   oc get pvc -n rhvp-inference
   oc delete namespace rhvp-inference rhvp-notebook
   ```
   Then check `oc get pv` for a volume whose claim was `rhvp-inference/ray-serve-llm-models`. A volume with the
   reclaim policy `Retain` stays after its claim is deleted; delete it with `oc delete pv <name>`. That deletes only
   the Kubernetes object: the backing disk (an EBS volume on AWS) stays until you delete it in your storage backend.
5. Rename your secrets file from `values-secret-rhvp-vllm-ray-inference-server.yaml` to
   `values-secret-vllm-ray-inference-server.yaml`.
6. Install again with `./pattern.sh make install`. The new install builds both images and downloads the model again.

Until you move it, set `PATTERN_NAME=rhvp-vllm-ray-inference-server` on every `make` target you run on it.
Without it, `load-secrets` can load the repo's template instead of your file and replace your token in Vault with
`none`, and `install` creates a second Pattern next to the old one. [AGENTS.md](AGENTS.md#updating-a-running-install)
has the details, including what to delete after a merge and the one target that ignores `PATTERN_NAME`.

## What to expect on the first install

The first install does a lot of work, in roughly this order:

1. The operators install, and Vault starts.
2. On AWS, the MachineSet job creates the GPU node. The GPU Operator then installs the NVIDIA driver on it.
3. The cluster builds the server image from `inference-server/Containerfile`. This is a large build: it pulls a
   multi-gigabyte CUDA development image and installs several gigabytes of wheels, so the build node needs plenty of
   free ephemeral storage. On an m5.2xlarge node it took 17 to 18 minutes.
4. The server pod stays Pending until a node advertises `nvidia.com/gpu`.
5. On its first start, the server downloads the model into the PVC `ray-serve-llm-models`, where it stays across
   restarts. vLLM and FlashInfer also compile GPU kernels. Those caches are not kept, so every new server pod compiles
   them again.
6. The pod turns Ready only once the model is loaded.

`./pattern.sh make install` waits at most 60 minutes for every Argo CD application to be Synced and Healthy, and
reports a failure if they are not. On a new AWS cluster it finished in 30 minutes, but a first install elsewhere
can outlast that wait. The failure undoes nothing: the pattern is already installed and its secrets loaded. To
recover:

```sh
oc get builds -n vllm-inference                  # is the image build still running, or did it fail?
oc logs -f bc/ray-serve-llm -n vllm-inference    # follow the latest build
oc start-build ray-serve-llm -n vllm-inference --follow   # only if the build failed
oc get pods -n vllm-inference                    # Pending = no GPU yet; Running but not Ready = still loading
./pattern.sh make argo-healthcheck               # re-check once things settle
```

To skip the wait entirely, install with `VP_SKIP_ARGO_HEALTHCHECK=true ./pattern.sh make install`, then run
`./pattern.sh make argo-healthcheck` later.

## Using the API

The server is reachable inside the cluster at `http://ray-serve-llm.vllm-inference.svc:8000`. From your workstation,
forward the port:

```sh
oc port-forward svc/ray-serve-llm 8000:8000 -n vllm-inference
```

In another terminal:

```sh
curl -s http://localhost:8000/v1/models

curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "qwen2.5-0.5b-instruct",
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
        "max_tokens": 64
      }'
```

The `model` field is `global.model.id`. Any OpenAI-compatible client works with `base_url` set to
`http://localhost:8000/v1`.

**Streamed answers.** With `"stream": true`, the server sends what vLLM has generated every 20 ms:
`server.streamBatchingIntervalMs: 20` in `charts/all/ray-serve-llm/values.yaml`. Each token, the first one included,
can wait up to 20 ms, and the last write goes out as soon as the answer ends, so a whole answer takes no longer. Ray
Serve LLM carries each write from the model's replica to the client as one message, so with many streams at once the
interval caps the messages: 32 streams make at most 1,600 a second, where one write per token makes one message per
token. To send each token as soon as vLLM generates it, set `0`; another number of milliseconds from 0.001 to 60000
sets another interval, and `null` gives Ray Serve LLM's own default, 50 ms (the chart does not set its
`RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS` variable). A server image built before this default changed keeps its own
default of 0 until it is rebuilt.

**Optional Route.** Set `route.enabled: true` in `charts/all/ray-serve-llm/values.yaml` in your fork and push. The
Route raises the router timeout to 10 minutes. It has no authentication: anyone who can reach the cluster's router
can use the model and the GPU.

## The notebook

Open it through its Route and log in with your OpenShift account. The proxy lets in only users who may update the
Service `notebook` in namespace `vllm-notebook`: that namespace's editors and admins, and cluster admins. Any
other logged-in user gets 403 Forbidden. To let someone in, give them the `edit` role there:
`oc adm policy add-role-to-user edit <user> -n vllm-notebook`.

```sh
oc get route -n vllm-notebook
```

The notebook is `inference_timings.ipynb`. It times the server in four sections:

1. **Server pod start to Ready.** Read from the pod's Kubernetes status, so this section runs only inside the
   cluster. Kubernetes records these times in whole seconds, and the server's probes check for its ready file
   every 2 seconds, so Ready can be recorded up to about 2 seconds after the server is serving.
2. **Time to first token.**
3. **Single-stream decode tokens per second.**
4. **Aggregate tokens per second at 1, 8 and 32 concurrent requests.**

How it measures:

- The prompts are distinct, generated from a fixed seed, and each has the same number of words (so about the same
  number of tokens).
- In sections 2 to 4, a warm-up with different prompts runs before the timed requests.
- Every request uses `temperature=0` and a fixed `max_tokens`.
- Tokens are counted from the server's usage report.

Every section measures this stock server live, in your run, and shows its result in seconds or tokens per second.

The pod copies the notebook folder into a scratch directory each time it starts, so your edits are lost when the
pod restarts. Download anything you want to keep. The notebook is generated by `notebooks/make_notebook.py` and is
committed without outputs.

## Compare two images

The pattern can compare two inference-server images on your cluster: the same model, the same GPU and the same
requests. It measures in rounds: each round starts side A, an identical copy of side A (its twin), side B and side
B's twin once each, in an order that rotates from round to round. The twins measure how far two starts of one image
land apart, and a difference between A and B counts only when it is larger than that. It is off by default. The
example in `values-global.yaml` compares two upstream vLLM releases, `vllm/vllm-openai` v0.32.0 (side A, the
baseline) and v0.33.0 (side B), both pinned by digest. Every ratio it reports is B/A.

### Plan it as a maintenance window

A run takes the pattern's own server down for its whole length. The comparison needs the server's GPU and its model
volume, so the runner scales Deployment `ray-serve-llm` to 0 before the first launch and back to 1 when the run
ends, whether it finished, failed or was stopped. When it is stopped, it asks the server back first, before it takes
the current side down; the server's pod then waits for the GPU. It tries the scale for about a minute and reads it
back to check.

With the default settings a run is 8 rounds of 4 server starts, plus one warm-up start per side: 34 server starts.
Each measured start is followed by three 60-second load levels, the power read and the teardown. One run with these
settings has been timed on a cluster: it took 3 hours 46 minutes on OpenShift with one NVIDIA L4, with upstream vLLM
0.33.0 and this pattern's server as the sides (the full-length run in "What has not been checked"). For 16 rounds (66
starts), scaling that run gives about 7 hours 20 minutes with the same two sides. That figure is scaled, not timed: no
run of that length has been timed, and it depends on how long each side takes to start.

The `ray-serve-llm` app ignores the Deployment's `replicas` on every install, also when the comparison is off: a sync
never changes the server's replica count. That keeps a sync during a run from bringing the server back early, and
it also means a server at 0 replicas stays at 0 until someone scales it.

If the server did not come back, the run says so: its Job exits 4, `run.server_restored` is `false` in the results,
the status ConfigMap and the termination message, and the log's last lines give the commands below. If the runner's
pod was killed outright (its node is lost, or it is force-deleted), nothing says so: the status ConfigMap stays at
phase `running` after the Job has ended, and the server may already be back while a side pod still runs. Check both
with `oc get pod -n vllm-inference -l app.kubernetes.io/name=image-compare-side` and
`oc get deployment/ray-serve-llm -n vllm-inference`. Either way, delete any side pod left behind first
(it holds the GPU and the model volume until its own time limit, up to about an hour and a half), then scale the
server back:

```sh
oc delete pod -n vllm-inference -l app.kubernetes.io/name=image-compare-side
oc scale deployment/ray-serve-llm --replicas=1 -n vllm-inference
```

In keda mode (`global.scaleOut.mode: keda`) the runner also paused the autoscaler, and Argo CD leaves that pause in
place, so remove it too, or the server stays at one pod and may be set back to 0:

```sh
oc annotate scaledobject/ray-serve-llm -n vllm-inference autoscaling.keda.sh/paused-replicas-
```

### Run a comparison

1. Wait until the first install has finished and the notebook image has been built: the runner takes its code, and
   pairbench (the comparison's sign test, Holm's correction and fewest rounds), from that image. A notebook image
   built before pairbench was added makes the Job fail at its start; rebuild it first
   (`oc start-build notebook -n vllm-notebook --follow`). With `image.override` on the notebook chart, your image
   must contain `notebooks/rhvp_compare` at `/opt/app-root/notebooks/rhvp_compare`, and the pinned pairbench, with
   its `dist-info` folder, in `/opt/app-root/lib/python3.12/site-packages`.
2. In `values-global.yaml`, under `global.compare`:
   - set `enabled: true`;
   - set the two `sides`: a `name`, an `image` (pin it by digest), and a `preset`: `vllm-openai` for an upstream
     vLLM OpenAI server image, `ray-serve-llm` for this pattern's own server image, or `custom` with your own
     `command` and `args`;
   - optionally give a side `args`, added after the preset's own. For `vllm-openai` they are `vllm serve` flags.
     For `ray-serve-llm` they are vLLM engine arguments, by their `vllm serve` flag names, and each becomes a
     setting of the vLLM engine: `--attention-backend FLASHINFER` sets `attention_backend`, `--max-num-seqs=64` sets
     `max_num_seqs`, `--enforce-eager` sets `enforce_eager` to true and `--no-enable-prefix-caching` sets
     `enable_prefix_caching` to false. The syntax is the server's own, not `vllm serve`'s: a list is one JSON list
     (`--cudagraph-capture-sizes=[1,2,4]`, where `vllm serve` takes `1 2 4`), a mapping is JSON, and `--no-` works
     for every boolean. Before Ray starts, the server checks each name against the vLLM in its image, and checks the
     values of booleans, whole numbers, numbers and lists. Choices, enums, mappings, config objects and the items of
     a list go to vLLM as given: the server does not check them, and vLLM's own config checks are expected to refuse
     most bad ones when the engine starts. The server refuses to start (exit 2) on a flag it cannot turn into a
     setting: a name that is not a vLLM engine argument (vLLM's OpenAI server settings, such as `--port`,
     `--api-key` or `--enable-auto-tool-choice`, included), a name that is not lower-case words, a flag that needs a
     value and has none, a value of the wrong kind for a boolean, whole number, number or list (`8k` is not a whole
     number here), the values `None`, empty and `null` (which read as no value), a short flag such as `-tp`, a
     dotted name, a flag given twice, a `--no-` flag with a value, a value with no flag before it, `--hf-token` (the
     server reads the token from `HF_TOKEN`), `--tokens-only` (Ray Serve LLM gives it to vLLM's OpenAI server
     settings only, not to the engine), `--model` and `--served-model-name` (the model comes from `global.model`),
     and two settings that Ray Serve LLM itself refuses once Ray has started, `--disable-log-stats` and a
     `--distributed-executor-backend` other than `ray`. `--config` and `--print-config` are the server's own
     options, not vLLM's, and `--help` lists these rules;
   - both sides may use the same image with different `args`, to compare two sets of engine settings on one image;
     only their `name`s must differ. Such a run has not been made on OpenShift;
   - check `runName`, `rounds` (`count`, `warmup`, `twins`), `load` and `analysis` (`alpha`, `primary`). The
     comments there explain each setting.
3. Commit and push. Argo CD creates the Job `compare-<runName>-<hash>` in `vllm-notebook`. On OpenShift the
   `notebook` app showed Progressing while the Job ran and Healthy once it had succeeded, and OutOfSync while an
   earlier run's Job and its config ConfigMap were still there, since the apps sync without pruning.
4. Follow it: `oc get configmap -n vllm-notebook -l app.kubernetes.io/component=compare-run`, or the Job's log.
5. Open `compare_images.ipynb` in the notebook to see the results.

To run again, change `runName` or any other value under `global.compare`. A changed config is a new run. A run whose
results are complete is never run again.

One comparison runs at a time. A runner that finds an older runner pod still Pending or Running in `vllm-notebook`
refuses to start: it changes nothing (no results file, no status, the server left alone) and exits 5, so its Job
reads `Failed`. This also covers a changed value in the notebook chart's `compare` settings, `image.override` or
`arch`, which makes a new Job for the same run while the first is still going. Push a new run after the current one
has finished, or delete the running Job first.

A run that ends partial (some launches failed, requests failed at some load level, or it was stopped) exits 1, so
its Job reads `Failed`, and we expect Argo CD to show the `notebook` app as Degraded until that Job is gone (not
tried on a cluster). The results of the launches that finished are kept. Do not just delete the Job: it is still in
Git, so the next sync (after any later commit) would create it again, and a run that is not complete runs again from
the start and takes the server down again. First set `enabled: false`, or change the config to start a new run, push,
and only then delete the old Job.

Setting `enabled: false` deletes nothing, because the apps sync without pruning. Delete old Jobs, the
`image-compare-config-*` and `compare-*` ConfigMaps and the PVC `image-compare-results` yourself when you no longer
need them.

### What a run does

A launch is one start of one server: start it, time its start, load it, take it down. The lineup is A, A~same, B,
B~same, where A~same is side A's twin: the same image, arguments and settings, under another name.

1. One unmeasured warm-up launch per side (`rounds.warmup`). It pulls the image and downloads the model to the
   shared model volume, so no measured launch pays for a download.
2. `rounds.count` rounds (8 by default), each launching every entry of the lineup once. The order rotates by one
   place from round to round, and runs reversed in the second set of four: round 1 is A, A~same, B, B~same; round 2
   is A~same, B, B~same, A; round 5 is B~same, B, A~same, A. With 8, 16 or 24 rounds every entry runs in every
   position equally often, and of every compared pair (B and A, each side and its twin) each runs first in half
   the rounds, so a slow drift in the machine lands on both. `python -m rhvp_compare validate` prints every
   round's order.
3. `rounds.twins` says which sides get a twin: `both` (the default), `A`, `B` or `none`. Without both twins no case
   can get a verdict; the other choices only shorten a run that checks the setup.

In each launch the runner starts the side as a pod in `vllm-inference`. The pod runs like the pattern's own server:
one GPU, the model volume, fresh caches. Every side pod after the first runs on the first one's node, so all
launches use the same GPU. The runner then measures:

- **Start-up.** Time to ready (until `GET /v1/models` lists the model), time to first answer (until the first
  generated text of a streamed request comes back), and the phases each server writes to its own log, such as
  loading the weights.
- **Load.** GuideLLM (pinned, `v0.8.1`) runs one level after another, at 1, 8 and 32 concurrent streams by default,
  with fixed prompt and output lengths and a fixed seed. Per level it records time to first token, inter-token
  latency and output tokens per second. It starts only after the side has given its first answer (above), and runs
  with its own check of the server turned off (`validate_backend=false`): that check asks for `GET /health`, and
  Ray Serve LLM's OpenAI app, which this pattern's server runs, has no `/health` route.
- **Energy.** Output tokens per joule at each level, from the GPU's own board power read from DCGM through the
  cluster's monitoring. This is GPU-only power: the rest of the machine is not in it, and the results label it so
  (case ids end in `tokens_per_joule[gpu]`). A level with fewer power samples than `energy.minSamples` (10) gets no
  figure. The mean power comes from DCGM's energy counter when the level has that many distinct counter readings,
  and from the power samples otherwise; when one load level's launches used both, `results.md` and the notebook name
  the launches of each. The DCGM exporter collects every 30 seconds by default, which gives about 2 samples in a
  60-second level, so while `global.compare.enabled` is true (and the energy source is not `none`) the pattern's
  ClusterPolicy sets the exporter's interval (`DCGM_EXPORTER_INTERVAL`) and its scrape interval to 2 seconds. We
  expect the GPU Operator to restart the DCGM exporter pods when the comparison is turned on or off. The pattern
  labels the `nvidia-gpu-operator` namespace `openshift.io/cluster-monitoring: "true"` so that the cluster's
  monitoring scrapes the exporter; the label is set on every install, also when the comparison is off. With
  `global.gpuOperators: reuse` the pattern sets none of this, and the cluster's ClusterPolicy must
  ([Reuse the cluster's GPU operators](#reuse-the-clusters-gpu-operators)).

GuideLLM now and then stops making progress at the end of a level, and the launch's load then times out. The launch
tries once more, from the start: the side is taken down, waits for the GPU, is started again and timed from that new
start, and GuideLLM runs with the same requests. Sent again to the same server, those requests could find their
prompts in its prefix cache, which no other launch has. Every figure of the launch then comes from that second try;
the first try's files stay in the launch's folder as `*.try-1.*` and its notes are marked `try 1:`. A second
time-out fails the launch with `LOAD_FAILED`. The launch's `load_timeouts` counts its time-outs and `load_retries`
says whether the load ran again (it stays 0 when the second load never began: the run was stopped, or the side
could not be taken down or started again); `starts` counts the side's starts in the launch, both tries and any
memory-check start included. `engine_restarts` counts the vLLM engines that the pattern's own Ray Serve LLM server
started again by itself inside one of those starts after vLLM's start-up memory check stopped them, both tries
included; they are not starts (see "On one machine"). Every time-out counts against its side, also when the launch
then finished: `analysis.load_timeouts` gives the totals per side (twins included) and each comparison its own over
its rounds, and `results.md` and the notebook say when one side timed out and the other did not, a difference the
verdicts do not show.

### How the verdicts are decided

The rule is fixed before the first launch and written into the results (`plan.analysis`):

- **Cases.** A case is one figure per launch: time to ready, time to first answer, and at each load level the median
  time to first token, the median inter-token latency, the output tokens per second and the output tokens per joule.
  Requests are never pooled across launches. Case ids look like `startup/first_answer_s` and `c32/ttft_ms_median`.
- **Ratios.** For each case and each round, side B's figure divided by side A's from the same round. The verdict
  uses the median of those ratios.
- **The noise floor and the bar.** For each side, the median over the rounds of side / twin, and the floor
  `abs(median - 1)`: how far two launches of one image land apart. A side's floor on a case is the largest over the
  cases of the same metric and role (for example every secondary inter-token latency), so one quiet level does not
  set a low bar for the others. The bar is side B's floor plus side A's. Each floor lists its spread and the rounds
  outside the usual range (named, never dropped), and is marked provisional from fewer than 8 rounds. When a side
  and its twin differ with an uncorrected p below 0.05, the results and the notebook say so; with the 28 such
  comparisons of a default run, one turns up by chance in up to about 1 run in 5 (fewer when a launch's cases move
  together).
- **The test.** An exact two-sided sign test over the rounds whose two figures differ.
- **Primary cases.** By default: time to first answer, and at the highest concurrency the median time to first
  token, the output tokens per second and the output tokens per joule. Only these share Holm's correction for
  testing several cases at once, so only their verdicts are findings. `analysis.primary` lists other case ids. Every
  other case is secondary: the same rule on its uncorrected p-value, so its verdict describes the run and is not a
  finding.
- **The verdict.** Outside the bar and p below alpha (0.05): B is FASTER or SLOWER for times, BETTER or WORSE for
  output tokens per second and tokens per joule. Inside the bar and p not below alpha: TIE. Inside the bar but
  significant, or outside the bar but not significant: UNRESOLVED. A win, a loss and a tie need the same evidence.
  A FASTER, SLOWER, BETTER, WORSE or TIE whose pairs had one side first more than three times as often as the other
  is UNRESOLVED (`order_unbalanced`); with the default plan that does not happen.
- **NO VERDICT**, with its reason, when a case cannot be graded: launches on more than one node
  (`more_than_one_node`); a launch of side A or B that failed on its own account, in a round where the other side
  did not (`side_failed`: its launch failed with `SIDE_FAILED`, `SIDE_NEVER_READY` or `LOAD_FAILED`, or requests
  failed at that load level; the rounds that are left would flatter the side that failed, and `lost` counts them);
  a figure of 0, such as no output tokens, on side A or B in any round, or on a twin in a round where its side also has
  a figure (`nonpositive_value`: a 0 gives no ratio; in a side's comparison with its twin it leaves the side with no
  noise floor, so every case of that floor group gets no verdict; the results name the side and the round, and the
  notebook does for a 0 beside a twin; a twin's 0 in a round where its side has no figure is neither graded nor named);
  one paired round (`single_measurement`); fewer rounds than any verdict needs (`too_few_rounds`); no twin, a twin on
  one side only, or a floor of exactly 0 (`no_floor`, `one_sided_floor`, `zero_floor`).

Every outcome is in `analysis.comparisons[].outcome` (`better`, `worse`, `tie`, `unresolved`, `no_verdict`), with
`reason` and the display word in `verdict`.

**Where the statistics come from.** The exact sign test, Holm's correction and the fewest rounds a verdict needs come
from [pairbench](https://github.com/eugo-inc/pairbench) 0.1.0 (its `pairbench.stats` functions `sign_test`, `holm` and
`min_rounds`), installed from PyPI with its hashes pinned in `notebooks/requirements-compare.lock`. The rest of the rule
is this pattern's own code (`notebooks/rhvp_compare/stats.py` and `analyze.py`): the ratios and their median, the noise
floors and the bar, the verdict table, the run-order check and the reasons for NO VERDICT. On every results file the
runner writes, the three functions give the same values as the pattern's own code gave before them: re-analyzing
recorded results with both gave byte-identical `results.json` and `results.md` files. The one difference: a results
file edited by hand to an alpha of 1 or more, 0 or less, or NaN (the plan takes 0.0001 to 0.5) now stops
`python -m rhvp_compare analyze` with an error, where the earlier code gave an analysis for 1 or more and for NaN, and
never finished for 0 or less. Apart from the full-length run on OpenShift, the runs with real servers and on OpenShift
described below came before pairbench was added, so their statistics were the pattern's own code throughout. The
full-length run was the first run on OpenShift with pairbench 0.1.0 doing these statistics.

With n rounds no p-value can be smaller than 2^(1-n), and Holm multiplies the smallest one by the number of primary
cases that got a p-value. A primary case with fewer than 2 rounds in which both sides have a figure above 0 gets no
p-value (and NO VERDICT) and leaves that count, so the other primary cases are corrected for fewer cases; the report and
the notebook print how many cases were tested and how many were declared. With the 4 default primary cases, fewer than 8
rounds give every primary case NO VERDICT (`too_few_rounds`, or `single_measurement` for a case with 1 paired round,
unless a reason the analysis checks first applies; this minimum counts every declared primary case); at 8 rounds a
FASTER, SLOWER, BETTER or WORSE needs all 8 rounds to lean the same way, and at 16 rounds 14 of the 16 (13 when
only 1 or 2 primary cases got a p-value). A secondary case needs at least 6 rounds. A failed launch takes its round out
of that case's count, so at 8 rounds one failed or unmeasured launch of A or B leaves the primary cases it touches
without a verdict. `python -m rhvp_compare validate` prints what a plan allows, and the runner prints it before the
first launch.

### Where the results are

The runner writes to the PVC `image-compare-results` (5Gi, ReadWriteOnce, mounted read-only in the notebook at
`/results`), one folder per run:

```text
<run id>/results.json                    the whole run; schema: notebooks/rhvp_compare/results.schema.json
<run id>/results.md                      a short table of the same
<run id>/launches/<NN>-<side>-<kind>/    server.log, guidellm.json, guidellm.log for each launch (plus *.try-1.* and
                                         server.attempt-1.log after a retry)
```

`<NN>` is the launch's number in run order and `<side>` is `A`, `A-same`, `B` or `B-same`. In mode `scaleout` a scored
launch's folder also has `server-2.log` (the second replica) and `router.log`. The run id is
`runName` plus the first 8 hex digits of the config's sha256. A results file written under the earlier rule
(schema `rhvp-image-compare/1`) is not shown by the notebook. Without access to the PVC:

- ConfigMap `compare-<run id>` in `vllm-notebook` holds `status.json` (phase, rounds and launches done, an estimate
  of the time left, failure codes, the load levels left out because requests failed, whether the server is back,
  the primary verdicts), rewritten after every launch, and `result.json`, the whole results file while it is
  smaller than about 900 kB.
- The runner container's termination message holds a summary of at most 4 KB: the status, the failure code, whether
  the server is back, the rounds done and the verdict counts.
- At the end of its log, the runner prints the whole results file as one line between
  `===== rhvp-compare results begin =====` and `===== rhvp-compare results end =====`.

The Job's exit code:

| Exit | Meaning |
|---|---|
| 0 | every launch finished, and the server is back |
| 1 | a partial run; its Job reads `Failed`, and the results of the launches that finished are kept |
| 2 | the config cannot be run (`PLAN_INVALID`) |
| 3 | the run failed outside a launch (`RUNNER_FAILED`), for example on a Kubernetes API error before the first launch, or, under docker, on a Docker API error while the runner reads the live server's state after the pulls (when the run was being stopped at that moment, it is partial instead: exit 1, with a note) |
| 4 | the server could not be scaled back, whatever else happened (`run.server_restored` is `false`) |
| 5 | another comparison was running, so this one did not start and changed nothing (`RUN_ACTIVE`) |

Each failed launch carries one of these codes in `launches[].error_code`:

| Code | Meaning |
|---|---|
| `GPU_NOT_FREE` | another pod still held the GPU after 15 minutes |
| `SIDE_FAILED` | the side failed: a bad image, an image that could not be pulled, no node, or the server exited (a server that exits at vLLM's start-up memory check is started once more first) |
| `SIDE_NEVER_READY` | the side did not list the model, or gave no answer, before its time limit |
| `LOAD_FAILED` | GuideLLM failed, or timed out in both tries of the launch, or its report could not be read (after one time-out the launch runs once more with the same requests: in mode `levels` the side is started again, in mode `scaleout` GuideLLM, the router and the replicas that had started are taken down and a new first replica starts; see "What a run does") |
| `STOPPED` | the runner was stopped during the launch |
| `RUNNER_ERROR` | anything else, such as an error from the Kubernetes API |

The run's own `run.error_code` is null when every launch finished, `LAUNCHES_FAILED` when some launches failed,
`REQUESTS_FAILED` when every launch ran but requests failed at some load level (that level is left out),
`STOPPED` when the Job was deleted, `RUN_TIMEOUT` when it reached its time limit (48 hours by default), and
`RUNNER_FAILED` when the run failed outside a launch. A stopped or timed-out run is analyzed on the launches it
finished. A config that cannot be run, or a run that found another one
going, writes no results file; `PLAN_INVALID` or `RUN_ACTIVE` then appears only in the log and the termination
message.

### On one machine, without a cluster

`scripts/compare-local.sh <config.json> <results folder>` runs the same runner, launches, load and analysis with
docker on one machine with an NVIDIA GPU, with GPU power sampled by `nvidia-smi` instead of DCGM.
`tests/fixtures/compare-local-mock.json` is a small config that needs no GPU: two GuideLLM mock servers.

- pairbench, which the GuideLLM image the runner runs in does not have, is installed for each run from
  `notebooks/requirements-compare.lock`: pip, in a throwaway container of that image, downloads it from PyPI, checks
  its hash and installs it, alone, into a temporary folder that the runner mounts read-only. So the machine needs
  access to PyPI, or to a mirror or proxy: `PIP_INDEX_URL`, `PIP_EXTRA_INDEX_URL`, `PIP_TRUSTED_HOST` and the proxy
  variables (`HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, upper or lower case), where set, are passed into that
  container. A failed install stops the script with exit 3 before the runner starts, after pip's own message.
- `SIDE_MEMORY` (for example `32g`) and `RUNNER_MEMORY` (default `8g`) limit the containers' memory. On a GPU whose
  memory is the machine's own, also lower `server.gpuMemoryUtilization` in the config: it is a share of all of it.
- The runner container may hold 65536 open files (`--ulimit nofile=65536:65536`, soft and hard; docker's default soft
  limit was 1024 on the machine measured, and depends on the docker daemon's settings). `RUNNER_OPEN_FILES` sets another
  whole number above 0, or, set but empty, leaves docker's default; anything else stops the script before docker runs
  (exit 2). In mode `scaleout` the router in it holds two connections for each request in flight, and at 1024 it stopped
  taking new connections at about 509 requests in flight. With docker's default, the router still raises its own soft
  limit to the hard one, but GuideLLM keeps the soft limit, so at 1024 it can hold at most about 1,000 connections. If
  docker refuses to start the runner with "error setting rlimit", set `RUNNER_OPEN_FILES` to a lower number, or set it
  but empty.
- `SERVER_CONTAINER` names a container that normally holds the GPU: the runner stops it before the first launch, once
  both images are pulled, and starts it again when the run ends, the counterpart of scaling the pattern's server on
  OpenShift. A stop during the pulls leaves it running. A container that was running when the run began but has
  stopped by itself (or been removed) by the end of the pulls is left as it is, and nothing starts it after the run:
  the run says so in `run.server_found_down`, `results.md` and the log's last lines, also when the run itself was
  stopped during the pulls.
- One comparison runs at a time here too: a second `compare-local.sh` refuses to start (exit 5) while the first
  runs. `docker stop` on the runner container, or Ctrl-C, cuts the launch short and saves the run as partial.
- Before each launch the runner waits until no other program uses the GPU (nvidia-smi, in the host's process
  namespace).
- On a GPU whose memory is the machine's own, vLLM checks the free memory while its engine starts, and stops the
  engine (`Error in memory profiling`) when another program on the machine frees memory in those seconds. A
  `vllm-openai` side's server then exits. The runner starts that side once more in the same launch and times its
  start from the new start; the launch's `start_retries`, `results.md` and the notebook say so. A second such exit of
  that start fails the launch (`SIDE_FAILED`).
- A `ray-serve-llm` side's server (this pattern's own) does not exit there: Ray Serve stops the replica whose engine
  stopped and starts a new one inside the same start of the server. The runner sees no exit and starts nothing again,
  so `start_retries` stays 0. It counts these restarts from the server's log instead, once it is done with that
  server, in the launch's `engine_restarts` and in the server record's own; `results.md` and the notebook list them.
  A Ray Serve replica counts once when its lines show `Error in memory profiling` and a new replica of the same
  deployment starts (prints its first line) after the first of those lines, however many times Ray repeats the error,
  also when a late copy of it comes after the new replica's first line. Not counted: a replica that stopped for any
  other reason, and a last replica with none after it. If Ray Serve gives up on the deployment and the server exits
  in its first start, the runner starts it once more whenever its log shows `Error in memory profiling` anywhere,
  whatever the last replica stopped for (a KV cache too small for the model's length, say): `start_retries` and the
  launch's note then count that exit as one at the memory check, and the replicas replaced before it still count in
  `engine_restarts` (a path only the unit tests have gone through). The side's start-up figures are timed from the
  server's last start, so they include the time of the engine starts that stopped inside it. The timed phases read
  from `server.log` add up the lines of every engine start in it, the stopped ones' included, while a moment such as
  the engine start is the first one in it, the stopped engine's.
- The same measurement of free memory sets the size of the server's KV cache, so memory that other programs take in
  those seconds shrinks it: in one launch of a smoke run a server got a small fraction of the KV cache the same
  image got in its other launches. Each launch's `server.log` has vLLM's `GPU KV cache size` line. Keep the machine as
  quiet as you can during a run.

### Comparing with this pattern's own server

Ray decides the vLLM version: the `ray[llm]` release pins exactly one vLLM. The comparison therefore works on whole
images, not on vLLM versions inside one image. To compare this pattern's server with an upstream vLLM image, use the
`ray-serve-llm` preset for one side, with the image from the internal registry pinned by digest
(`image-registry.openshift-image-registry.svc:5000/vllm-inference/ray-serve-llm@sha256:<digest>`; `oc get istag
ray-serve-llm:latest -n vllm-inference` shows the digest). The run id comes from the config only, so an image rebuilt
under the same tag is not a new run: change the digest, or `runName`.

Time to first token and inter-token latency are timed where GuideLLM receives the streamed text. A serving layer
that sends several generated tokens in one streamed write moves the first token later and shortens the measured
gaps between tokens, compared with a server that sends each token as it is generated. The `ray-serve-llm` preset
starts its sides with `RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS=20` and `RHVP_STREAM_BATCHING_INTERVAL_MS=null`, so they
write a streamed answer every 20 ms, as the pattern's server does by default ("Streamed answers", under "Using the
API"). The second variable sets the server's `stream_batching_interval_ms` to `null` whatever the side's `llm.yaml`
holds, and Ray Serve LLM's variable then decides. With docker that file is the run's own, which also leaves the key
`null`; on OpenShift a side reads the live server's ConfigMap, whose interval the variable replaces. An image of the
server built before these settings existed ignores the key with a warning and does not know the second variable, and
Ray Serve LLM's variable sets the same. A side's own `env` can set either variable to another value, such as
`RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS=0` (each token in its own write) or `50`, Ray Serve LLM's own default. With any
interval above 0, these two figures of a `ray-serve-llm` side and a `vllm-openai` side, which writes each token as it
is generated, can differ for that reason alone, and the comparison does not correct for it. Output tokens per second,
over the whole level, is not timed per token.

### What has not been checked

- The rule with twins (rounds of A, A~same, B, B~same; the bar from the twins) has run with real servers in three
  comparisons with docker described here, all on one machine with one GPU whose memory is the machine's own
  (`scripts/compare-local.sh`), and in one on OpenShift (the full-length run below). Later runs with real servers under
  the same rule, one of them with compile caches kept between starts, are not among the three. Each of the three was
  planned as 8 rounds with a twin for both sides, after one warm-up launch per
  side, and in each both sides used the `ray-serve-llm` preset: this pattern's own server. Two finished all 8 rounds (34
  launches each). The third was stopped in round 7 by a script around the runner that stops a run when the machine's
  free memory runs low: the runner recorded the launch it was in as `STOPPED`, saved the run as partial and analyzed the
  6 rounds it had finished. No other launch failed, and the runner never had to start a server again after vLLM's
  start-up memory check (`start_retries` 0). In some starts of two of the runs, vLLM's start-up memory check stopped an
  engine and Ray Serve started a new one inside the same start, as "On one machine" describes; the server logs show it,
  but these runs came before the engine restart count (`engine_restarts`) and their records do not have it. GuideLLM
  timed out in six launches across the three runs; each of them ran again from a new start, as "What a run does"
  describes, and finished. These runs show that the runner, the load and the rule work end to end with real servers;
  their figures are not reported here (the results through this pattern's server in "Partner results: Eugo" come from
  later runs). Not among the three: an earlier try of one of the two that finished, with the same settings and
  comparison code, which finished its 2 warm-up and 15 scored launches before it was stopped the same way in round 4
  and was saved as partial, and other tries that were stopped in their first warm-up launch, before any scored launch.
- What those three runs leave unchecked. One machine, one GPU, docker only, and one model: the example's, already on the
  model volume, so the warm-up launches downloaded nothing. Not the default settings: one load level (1 stream for 5 s,
  64 prompt and 16 output tokens) instead of three 60-second levels, `gpuMemoryUtilization` 0.12, and
  `startup/first_answer_s` as the only primary case, so none of those three runs graded the default primary cases (the
  full-length run on OpenShift below did). No energy (`energy.source: none`). No `vllm-openai` or `custom` side, no live
  server stopped and started again (`SERVER_CONTAINER`), and no warm compile cache. Images built for these runs, not by
  the pattern: two images built on
  vLLM 0.33 (0.33.0 and a development build of it), each with Ray Serve LLM and this pattern's server files; the 0.33.0
  one got Ray 2.60.0, with one import line in Ray changed for a vLLM module that moved in 0.33. The image the cluster
  builds from `inference-server/` (vLLM 0.29.0) was not a side in them; it has been a side only in two runs on
  OpenShift below: the first one, without twins, and the full-length one, with twins. In one of the three runs both
  sides started through a wrapper `command` that then ran
  the pattern's entrypoint, on the same images with a test layer added, which on one side also changed how the server's
  processes read the model's weights: test code in those processes read every page of the larger weight tensors before
  vLLM copied them. In that run the wrapper also recorded the page-cache state of the model's files before each start,
  and a process outside the containers mapped the model's file and touched its cached pages as each side started.
  Earlier code: the comparison code (`notebooks/rhvp_compare`, `scripts/compare-local.sh`) of commit `7ec0b75`, comments
  aside, and server files with an earlier form of the engine-flag handling, never merged, which read each value as YAML
  and checked nothing against vLLM's engine arguments. The runner's later changes, such as the engine restart count
  (`engine_restarts`) and the CUDA cache of a docker side with a warm compile cache, were not in them.
- Before those, real inference servers ran in two smoke runs, under the earlier rule (rounds of A and B, no twins), with
  docker on one machine with one GPU (`scripts/compare-local.sh`): the example's two images (vLLM v0.32.0 and
  v0.33.0) and model, one warm-up launch per side and 2 scored pairs, but not the example's settings (30 s per level
  instead of 60, `gpuMemoryUtilization` 0.1, `maxModelLen` 2048). The second run finished all 6 launches: each
  server started as an arbitrary UID, listed the model and answered; the runner read the start-up phases from its
  log and its version from `GET /version`; GuideLLM measured both sides at all three levels with no failed request;
  a stand-in container playing the live server was stopped before the first launch and started again after; and
  one side, stopped by vLLM's start-up memory check, was started once more and finished its launch (see "On one
  machine"). The first run, from before that second start existed, lost one of its four scored launches to the
  same check and ended partial. With 2 pairs no verdict was possible by design; the runs checked the harness, and
  their figures say nothing about the two releases. The Kubernetes backend has started real servers only on
  OpenShift (see below).
- Tokens per joule has been computed from real power samples in the two smoke runs, from nvidia-smi (2 samples a
  second), and from DCGM in the three runs in mode `levels` on OpenShift described below; the three runs with twins
  under docker measured no energy. On OpenShift the reader found the side pods' power in the cluster's monitoring for
  every scored level (8 in the first run, 12 in the second, 96 in the full-length run), each from DCGM's energy
  counter. The first two runs had 15 power samples in each 30-second level: one every 2 seconds, the interval that the
  pattern's ClusterPolicy fields (`spec.dcgmExporter.env`, `spec.dcgmExporter.serviceMonitor.interval`) ask for while
  the comparison is on. The full-length run had 30 or 31 power samples in each 60-second level, with the same 2-second
  interval set in the cluster's own ClusterPolicy, not by the pattern. Which of the DCGM label names it
  matches on (`exported_pod`, `exported_namespace`, `pod`, `Hostname`) the exporter used was not recorded; otherwise the
  reader is tested only against hand-written answers in the documented format (a Prometheus `query_range` matrix).
- Four comparisons on OpenShift are described here, all complete, on three throwaway clusters on AWS (OpenShift
  4.22.18, three m5.2xlarge nodes that are both control plane and workers, and the pattern's g6.2xlarge node with one
  NVIDIA L4). In each, Argo CD created the Job, the runner's pod ran under the `restricted-v2` security context
  constraint, the runner scaled the server to 0 and brought it back to one Ready pod, and no side pod was left. The
  first three had no twins, so every case in them got NO VERDICT, as runs without twins must. The last one, the
  full-length run, had twins. They were:
  - Mode `levels`, with the comparison code of an earlier commit of `main`: side A upstream `vllm/vllm-openai` v0.33.0,
    side B this pattern's own server from the cluster's internal registry (preset `ray-serve-llm`, vLLM 0.29.0), one
    warm-up launch per side, then 2 rounds without twins, 30 s at each of 1 and 8 concurrent streams. All 6 launches
    finished, in 29 minutes, with DCGM energy figures; side B's engine restart count was 0 in each launch (a count not
    yet seen above 0 with vLLM 0.29.0), and the server answered requests after the run.
  - Mode `levels` again, upstream vLLM v0.32.0 and v0.33.0, 1 round without twins or warm-up, 30 s at each of 1, 4,
    8, 16, 32 and 64 concurrent streams, with DCGM energy figures: the levels run behind the surge rate of the next run
    ("Picking the surge rate"). It took 21 minutes.
  - Mode `scaleout`, with the code described here apart from the statistics (the pattern's own, from before pairbench
    was added), upstream vLLM v0.32.0 and v0.33.0 ("The benchmark's scale-out mode").
  - The full-length run, on November 23, 2026, on a new cluster whose owner had already installed Node Feature Discovery
    and the NVIDIA GPU Operator from OperatorHub. The pattern was installed from a branch with a new setting,
    `global.gpuOperators: reuse`, that reuses those two Operators instead of installing its own. That setting is now on
    `main` ([Reuse the cluster's GPU operators](#reuse-the-clusters-gpu-operators)). Mode `levels` with the comparison's
    default settings: side A upstream `vllm/vllm-openai` v0.33.0 (preset `vllm-openai`), side B this pattern's own server from the cluster's
    internal registry (preset `ray-serve-llm`, vLLM 0.29.0, which then sent each streamed token in its own write, before
    the default became a write every 20 ms), one warm-up launch per side, then 8 rounds with twins, 60 s
    at each of 1, 8 and 32 concurrent streams. All 34 launches finished, in 3 hours 46 minutes, with DCGM energy
    figures. No engine was started again and no load timed out. All 4 primary cases got a verdict, each in upstream's
    favor (medians of A and B): time to first answer SLOWER (73.47 s and 200.36 s), the median time to first token at 32
    streams SLOWER (89.5 ms and 200.1 ms), output tokens per second at 32 streams WORSE (4102 and 2044 tokens/s), and
    output tokens per joule at 32 streams WORSE (56.9 and 31.6 tokens/J). The two sides differ in both vLLM version and
    serving stack, so the run does not say which of the two made the difference.

  Not run on OpenShift: a run that ends partial or is stopped (the stop path and the early restore on a stop), the
  refusal of a second run, keda mode during a run (the runner's pause), a side with `args` of its own, a `custom`
  side, a GuideLLM time-out and its new start, a server started again after vLLM's start-up memory check, and a node
  with more than one GPU. The side pods' security context
  constraint was not recorded. Before those runs, the runner's Job, with the chart's RBAC, ran on a plain Kubernetes
  cluster (kind) against GuideLLM's mock server: it scaled a stand-in server to 0 and back, wrote the status ConfigMap
  and the termination message, and, when its Job was deleted mid-launch, recorded the launch as `STOPPED`, deleted the
  side and brought the server back within seconds. That run came before the refusal of a second run, the scale
  read-back, the early restore on a stop and the twins. Under docker (`scripts/compare-local.sh`), against the same mock
  server, a second run started during a run refused (exit 5) and changed nothing, and a runner stopped mid-launch saved
  the run as partial / `STOPPED` and started the stand-in live server again.
- DCGM's answers are parsed under both the old and the new DCGM exporter metric names in tests; the runs on OpenShift
  read one of them from a real exporter, which one was not recorded.
- `ray-serve-llm` sides finished scored launches in the three runs with twins under docker, with and without `args`
  (`--attention-backend FLASHINFER`, and in one run also `--safetensors-load-strategy eager`), but their servers turned
  `args` into engine settings with the earlier form above, not with the syntax and checks in "Run a comparison". The way
  the server now turns `args` into engine settings was run side by side against `vllm serve`'s own parser for vLLM
  0.33.0, on 139 sets of flags. Where both took a set, they gave the same setting, apart from the syntax in "Run a
  comparison", `--reasoning-parser none` (which `vllm serve` turns into no parser and the server passes on as the text
  `none`) and `--optimization-level 3` (the number 3 here, the text `3` from `vllm serve`; both are the same level once
  vLLM reads them). The server took five sets that `vllm serve` refuses. One is `--no-disable-log-stats`: `vllm serve`
  takes that flag only as `--disable-log-stats`, and the server's syntax takes `--no-` for every boolean. The other four
  are values the server does not check: `--compilation-config 3`, an unknown key in `--quantization-config`, a
  `--kv-transfer-config` that vLLM finds incomplete, and `--cudagraph-capture-sizes=["a"]`. Building vLLM 0.33.0's
  engine config on CPU refused the first three of those four and accepted the last; no engine was started. For vLLM
  0.29.0, which this pattern's image pins, only the engine arguments' declared types at that tag were read; nothing was
  run with it.
- The length of a run with the default settings, and so of the server's outage, has been timed in one run only: 3 hours
  46 minutes for 34 server starts, in the full-length run on OpenShift above, with one NVIDIA L4 and the two sides it
  compared, and the server was Ready again about 3 minutes after the run ended. The runs with twins under docker, with
  5 s of load at one level, do not time it.

## Scale out

The server can grow under load in two ways. Both are off by default: a default install runs one server pod with one
vLLM replica, and its charts render as they did before scale out existed.

| Layer | Switch | What it adds | Who decides |
|---|---|---|---|
| Inside the pod | `server.autoscaling.maxReplicas` above 1, in `charts/all/ray-serve-llm/values.yaml` | vLLM replicas in the one server pod | Ray Serve's own autoscaler |
| Across pods | `global.scaleOut.mode: keda`, in `values-global.yaml` | whole server pods | OpenShift: Red Hat's Custom Metrics Autoscaler, the supported build of KEDA |

`global.scaleOut.mode` takes `none` (the default) or `keda`. The values check (`scripts/validate-values.sh`) and the
chart render both refuse any other value with a message, rather than falling back to `none`. Serving one model across
several machines with Ray, as one Ray cluster, is out of scope here; OpenShift AI offers KubeRay for that. The layer
inside the pod does not depend on `global.scaleOut.mode`, and the two layers can be combined; that combination has not
been tried.

### Inside the pod: more vLLM replicas

Ray Serve adds a vLLM replica when the requests in flight per replica rise above a target, and removes one when they
fall. It is part of the pattern's Ray release: no new package and no operator. To turn it on, set these in
`charts/all/ray-serve-llm/values.yaml` in your fork and push. This example is for a node with 4 GPUs, growing from
one replica to four:

```yaml
server:
  autoscaling:
    minReplicas: 1
    maxReplicas: 4
    targetOngoingRequests: 8   # requests in flight per replica that Ray Serve aims for
  gpuPerReplica: 1             # GPUs each replica asks Ray for
  gpuCount: 4                  # GPUs the pod asks for
```

The chart render and `scripts/validate-values.sh` refuse these settings, each with a message that names the key:

- `maxReplicas` above 1 without `targetOngoingRequests`. Ray Serve LLM's own default target is 10^9 requests in
  flight per replica, so the replica count would never grow.
- `maxReplicas` times `gpuPerReplica` above `gpuCount`.
- `gpuPerReplica` above 1 for a replica with one worker, or, with `tensor_parallel_size` times
  `pipeline_parallel_size` above 1, a `gpuPerReplica` other than 1 or that product: each worker needs a whole GPU.
- Replicas that share a GPU (`gpuPerReplica` below 1) with `engineKwargs.gpu_memory_utilization` above
  `gpuPerReplica` minus 0.025, such as above 0.475 for 0.5 or above 0.225 for 0.25. Each vLLM replica claims that
  fraction of the whole GPU's memory when it starts and checks that it is free, and each running replica also holds
  memory outside it, such as its CUDA context. So each replica leaves 0.025 of the GPU (about 576 MiB of an L4's
  23,034 MiB) outside its share, and the memory left free grows with the number of replicas on the GPU. That
  allowance is an estimate: no CUDA context was measured for it. If a later replica still stops at vLLM's start-up
  memory check, lower `gpu_memory_utilization` further.

With `tensor_parallel_size` above 1, each replica needs that many GPUs. The chart does not check this; the server
checks it when it starts, and exits with code 2 when Ray sees too few GPUs.

**Half a GPU each is a test setup.** The default AWS node has one L4. On it, a second replica can only share that
GPU (`gpuPerReplica: 0.5`, with `gpu_memory_utilization: 0.4`). Two replicas on one GPU add no GPU compute: they take
turns on it, and each has less memory for its cache. Use that setup to watch the autoscaler work, not to serve more.
The real case is a node with several GPUs. On OpenShift, on the default AWS node, a server with this setup grew from
one replica to two under load, and both replicas answered requests; a node with several GPUs has not been tried (see
"What has not been checked for scale out").

What you can see:

- The server's log has one `rhvp-scale` JSON line each time a replica count changes, for example
  `{"event":"rhvp-scale","ts":1794551388.123,"app":"llm","deployment":"LLMServer:qwen2_5-0_5b-instruct","from":1,"to":2,"reason":"target"}`.
  `reason` `target` is the autoscaler's decision; a `running` line follows once the new replica serves. While
  `maxReplicas` is above `minReplicas`, the server checks the counts every second. In the run on OpenShift, these
  lines reached the pod log inside Ray's own JSON log records, as the text of each record's `message` field, so
  search for `rhvp-scale` anywhere in a line.
- `oc exec -n vllm-inference deploy/ray-serve-llm -c server -- python rhvp_status.py` prints the app's state, then
  one line per deployment, such as `LLMServer:qwen2_5-0_5b-instruct: running 2, target 2`.
- The pod stays Ready while a replica is added or removed.
- Ray's Prometheus metrics, vLLM's among them as `ray_vllm_*`, are served on port 8080 in every install
  (`server.metricsPort`), on all of the pod's addresses. The pattern's Ray release (2.60.0) checks no token on that
  port: any pod in the cluster can read the metrics at the pod's IP, as it can reach the API on port 8000. A Ray
  build with token authentication on for its metrics endpoint answers 401 there to a request without the Ray
  cluster's token. Only keda mode declares the port on the pod, adds it to the Service and scrapes it with a
  ServiceMonitor, which sends that token ("Across pods", below).

A server image built before scale out existed ignores the new settings (it logs a warning for each), so its replica
count never grows and it writes no `rhvp-scale` lines. After the push, the rebuild job builds a new image.

### Across pods: Ray Serve pods scaled out by OpenShift

With `global.scaleOut.mode: keda`, Red Hat's Custom Metrics Autoscaler adds whole server pods while requests queue,
and removes them after a cooldown. Ray Serve and vLLM inside each pod stay as they are. The mode adds:

- the operator `openshift-custom-metrics-autoscaler-operator` (channel `stable`, from `redhat-operators`) in
  namespace `openshift-keda`, and the app `keda-config` with its KedaController `keda`;
- in `vllm-inference`: a ScaledObject `ray-serve-llm` that scales Deployment `ray-serve-llm` between
  `scaleOut.minPods` (1) and `scaleOut.maxPods` (2), a ServiceMonitor that scrapes the server's metrics port, the
  ServiceAccount, Roles and TriggerAuthentication with which the autoscaler reads the cluster's monitoring, and a
  Secret `ray-serve-llm-metrics-token` with the token for Ray that the scrape carries (below).

The signal is vLLM's count of waiting requests, `ray_vllm_num_requests_waiting`, summed over the server pods and
read from the cluster monitoring's Thanos Querier. A pod is added while more than `scaleOut.waitingRequestsPerPod`
(4) requests wait per pod. The settings are under `scaleOut` in `charts/all/ray-serve-llm/values.yaml`.

The scrape carries a token. In keda mode the server starts Ray with the token in Secret `ray-serve-llm-metrics-token`
(a file mounted at `/etc/ray-auth/token`, named by `RAY_AUTH_TOKEN_PATH`), and the ServiceMonitor sends the same token
as `Authorization: Bearer <token>`. A Ray build with token authentication on for its metrics endpoint refuses a scrape
without it (401): Prometheus would store nothing, and the server would never scale out. The pattern's Ray release
does not check a token on that port; it uses this one as the token of the Ray cluster it starts, in place of one it
would make itself. It is the token of the whole Ray cluster in each server pod, not a token for metrics only, and the
cluster's monitoring keeps a copy in its scrape configuration. If the Secret is missing, a new server pod waits for it
and does not start.

Every Ray process in a server pod reads the token file when that process starts: the Ray head, each worker process
Ray adds later, and a process that attaches, such as `rhvp_status.py`. The chart mounts the file with `subPath`, which
Kubernetes does not update in a running container, so all of them keep the token the pod started with. The cluster's
monitoring reads the Secret itself, so when the Secret's value changes, the scrape sends the new token while the
running pods keep the old one, and a Ray build that checks the token refuses the scrape (403) until the pods are
replaced. On the pattern's Ray release nothing shows, but delete the server pods after every change all the same:

```sh
oc delete pod -l app.kubernetes.io/name=ray-serve-llm -n vllm-inference
```

The chart makes the token, 64 random letters and digits, when Argo CD first creates the Secret, and an ignore rule on
the server's app keeps that value on later syncs. To change it, put a new value in the Secret's `token` key, then
delete the server pods. The value can also change on its own once: the ignore rule comes with the clustergroup app and
the Secret with the server's app, and when keda mode is turned on in a running install, a second sync of the server's
app before its rule arrives replaces the token. If the metric stays missing after you turn keda mode on, delete the
server pods. Neither case has been checked on a cluster. In the one run on OpenShift, where keda mode was turned on in a
running install, the cluster's monitoring had no series for the metric before the first request reached the server, also
after the server pod had been deleted once; under load it had the metric, and the server scaled out.

Before you turn it on:

- **Monitoring for user-defined projects** must be enabled on the cluster: `enableUserWorkload: true` in ConfigMap
  `cluster-monitoring-config` in `openshift-monitoring`. This is Red Hat's prerequisite for the autoscaler, and the
  pattern does not change that cluster setting.
- **A second pod needs a second GPU:** a second GPU node, or GPU time-slicing on the one node
  (`timeSlicing.enabled: true` in `charts/all/nvidia-gpu-config/values.yaml`, which offers each GPU as two; with
  `global.gpuOperators: reuse`, in the cluster's own ClusterPolicy). Time-
  slicing has the same limit as half a GPU per replica: no extra compute. Each pod still sees the whole GPU memory,
  so set `server.engineKwargs.gpu_memory_utilization` to 0.4 with two shares. Nothing checks that setting in this
  mode; with more, the second pod fails to start. Time-slicing applies to every GPU node and every namespace, and the
  image comparison checks only `vllm-inference` for other GPU pods: while it is on, a GPU pod from another namespace
  can share the GPU during a timed launch, and nothing refuses or flags the run (the GPU's product label, which the
  results record, ends in `-SHARED`). Turn it off before a comparison in mode `levels`. The comparison's mode
  `scaleout` with `scaleOut.sharedGpu: true` needs it on, with two shares ("The benchmark's scale-out mode"); keep
  other GPU work off the GPU nodes for that whole run, since the run catches only a pod that still holds the second
  share when the second replica starts.
- **Pods on more than one node** need the model volume as ReadWriteMany (`modelStorage.accessMode`), and a StorageClass
  that offers it. A volume's access mode cannot change after it is created: on a running install, delete PVC
  `ray-serve-llm-models` first, and the model downloads again. Use `compileCache.mode: shared`, not `node`, there.
- **How soon.** Three clocks run one after another: Ray exports vLLM's gauge every 10 seconds, cluster monitoring
  scrapes it every 15 seconds, and the autoscaler reads it every 15 seconds. A pod is asked for from a few seconds up
  to about 40 seconds after requests start to wait. The new pod then starts like any server pod: it downloads nothing new, but it
  loads the model and compiles its kernels. `compileCache.mode: node` or `shared` keeps the compiled kernels on a
  volume (PVC `ray-serve-llm-compile-cache`), so a later pod finds them.
- **Clients with open connections.** A Service spreads connections, not requests. A client that keeps its
  connections open, such as GuideLLM, keeps sending to the pods it already reached, and a new pod gets almost none
  of its requests. Clients that open new connections reach the new pods.
- **Operator updates.** The Subscription follows `stable` with automatic updates. Upstream KEDA 2.21 refuses the kind
  of token this pattern's TriggerAuthentication uses (a bound ServiceAccount token) unless the operator maps it to a
  token audience. If a Red Hat release based on it does the same, the server stops scaling while the operator still
  looks healthy. Red Hat's current release is based on KEDA 2.19, which needs no mapping. A mapping alone does not
  fix it for this pattern: KEDA then mints the token for that audience, and the Thanos Querier's proxy, whose
  settings belong to the cluster's monitoring, does not accept it. What works is a long-lived token Secret for
  ServiceAccount `thanos` in the TriggerAuthentication, or KEDA's legacy token mode, which KEDA calls insecure.

Turning it off: set `global.scaleOut.mode: none` and push. The apps sync without pruning, so the operator, its
namespace, the `keda-config` app and the objects in `vllm-inference` stay, and the ScaledObject keeps scaling the
server. Delete them yourself:

```sh
oc delete scaledobject ray-serve-llm -n vllm-inference
oc delete triggerauthentication keda-trigger-auth-prometheus -n vllm-inference
oc delete servicemonitor ray-serve-llm -n vllm-inference
oc scale deployment/ray-serve-llm --replicas=1 -n vllm-inference
```

The last command is needed because the Deployment keeps the pod count the autoscaler last set. What else stays is
harmless, and you can delete it when you no longer want it: ServiceAccount `thanos` and its Roles
`thanos-metrics-reader` and `keda-operator-token-creator` and Secret `ray-serve-llm-metrics-token` in
`vllm-inference`, the Argo CD application `keda-config`, and the operator with its namespace `openshift-keda`. Delete
that Secret only once the sync has replaced the server pod, which it does because the pod no longer mounts it.

The image comparison pauses the autoscaler for its run (the annotation `autoscaling.keda.sh/paused-replicas: "0"` on
the ScaledObject), and removes the pause when the run ends.

### The benchmark's scale-out mode

`global.compare.mode: scaleout` measures how fast each image brings a second replica online under load, and how much
of that load stays within latency goals. It keeps the comparison's rounds of A, A~same, B and B~same, its statistics
and its verdicts ([How the verdicts are decided](#how-the-verdicts-are-decided)); the default mode, described above,
is `levels`. `scaleout` runs with docker (`scripts/compare-local.sh`) and as the OpenShift Job ("On OpenShift",
below). The commented example at the end of `global.compare` in `values-global.yaml` shows the settings.

Each scored launch, a twin's as well:

1. starts one replica of the side and times it to its first answer;
2. starts a small router in front of it, which sends each request to the replica with the fewest requests in flight;
3. sends requests through the router at a fixed rate (`scaleOut.requestRate`, for `scaleOut.surgeSeconds`) with
   GuideLLM;
4. at a fixed time after the first request (`scaleOut.stepAfterSeconds`, the forced step) starts a second replica of
   the same image, whatever the load. The second replica joins the router once it answers. Both images get their
   second replica at the same point, so an image that queues less, and would ask for a replica later, is still timed
   on the same schedule;
5. times the second replica to its first answer, with the phases from its log, and counts its share of the requests.
   A second replica that exits at vLLM's start-up memory check is started once more, as a side is (see "On one
   machine"), and its time to first answer still counts from when it was first asked for, as an operator would see
   it; its server record's `start_retries` says so. A `ray-serve-llm` second replica whose vLLM engine Ray Serve
   started again inside its start does not exit; its server record's `engine_restarts` counts those, and its time to
   first answer includes them, in each of its starts;
6. reads GuideLLM's share of the requests that met the latency goals (`scaleOut.ttftMs` for the first token,
   `scaleOut.tpotMs` between tokens).

A warm-up launch starts one server; a scored launch starts two. Each launch keeps one record per server it started
(`servers`: replica, command, environment, GPU request), and `starts` counts them. With 8 rounds and the warm-up, a
run is 34 launches and 66 server starts. We estimate that at about 5 to 7 hours with the example's settings (a
300-second surge per scored launch); no run of that length has been timed on a GPU or a cluster, so take that as a
rough figure. The one run on OpenShift, 2 rounds without twins or a warm-up (4 launches, 8 server starts, a
420-second surge in each), took about 38 minutes.

When GuideLLM times out, the launch runs once more from a new first replica, as a launch in mode `levels` does ("What
a run does"): GuideLLM, the router and the replicas that had started are taken down, a new first replica is started
and timed, and the surge runs with the same requests and a new second replica. Sent again to the first replica, the
surge would find its own requests in that replica's prefix cache, which no other launch has. Every figure of the
launch then comes from that second try; the first try's files stay in the launch's folder as `*.try-1.*`, its server
records stay in the launch, marked `discarded` (a memory-check retry of a discarded replica is counted there, and
`results.md` names that replica), the launch's `load_retries` is 1, and `results.md` and the notebook list the
launch. A second time-out fails the launch with `LOAD_FAILED`. A launch that fails or is stopped before its second
try starts GuideLLM (a replica that cannot be stopped, a new first replica that does not start, or the run being
stopped) is listed as one that did not run again; it has no figures. Its first try's files are its `*.try-1.*` files,
and `results.md` and the notebook say so, unless the run was stopped while the timed-out GuideLLM was still being
taken down: that try was never set aside, and its files keep their own names.

The two primary cases are the second replica's time to first answer (`scale/first_answer_s`) and that share of the
requests within the goals (`surge/slo_attainment`). With Holm's correction over two cases, 7 rounds are the fewest
that can give a verdict, and at 8 rounds all 8 must lean the same way. For the share within the goals, BETTER means
side B met the goals for more of the requests. Each case is a floor group of its own. A figure of 0 is not a ratio: a
surge in which no request finished, or none met the goals, gives 0 for the share and for goodput, and that case gets
NO VERDICT (`nonpositive_value`), as a 0 does in mode `levels`, unless a reason the analysis checks first applies
(launches on more than one node, or a side that failed). The other cases are secondary, among them when a
server's own `rhvp-scale` lines show a load-triggered scale-up. The `llm.yaml` the runner writes for this pattern's
server fixes one replica (`min_replicas` and `max_replicas` 1), so a side with preset `ray-serve-llm` logs no
scale-up and that case stays empty for it, which says nothing about the server's autoscaling. Only a side that brings
its own config with more replicas allowed (its `env` setting `RHVP_CONFIG` to such a file in its image) can fill it.
Energy is not measured in this mode.

With `scaleOut.sharedGpu: true` (the default) both replicas of a side share one GPU: `server.gpuMemoryUtilization`
defaults to 0.4 then, and the plan refuses more than 0.475. With docker the setting does not place the replicas;
`REPLICA_GPUS` does (below), and the run is refused before anything changes when the two disagree: `sharedGpu: true`
needs both replicas on the same GPU (leave `REPLICA_GPUS` empty), `false` a different GPU id for each (such as `0,1`).
Before the first launch the runner reads, with `nvidia-smi`, the GPUs each replica's device request reaches, so a GPU
id the machine lacks fails there, and so do two requests that reach the same GPU with `sharedGpu: false` (such as
`0` and that GPU's UUID); every server record keeps the request (`gpus`) and those GPUs' UUIDs (`gpu_uuids`), and
`results.md` and the notebook show both for each replica. In a container given a MIG device, `nvidia-smi` lists the
parent GPU, so two MIG devices of one GPU show the same GPU UUID, and the server records, `results.md` and the
notebook show the parent GPU's UUID for a MIG device. Two MIG device requests (`REPLICA_GPUS` such as `0:0,0:1`, or
two `MIG-...` UUIDs) are compared instead by the MIG device UUIDs that `nvidia-smi -L` lists through each, so one MIG
device written two ways (`0:0` and its own `MIG-...` UUID) is refused too. When `nvidia-smi -L` lists no MIG device
UUID for one of them, the run goes on, and its notes say that the two could not be checked. A MIG device and a whole
GPU are compared by the parent GPU's UUID. A side with `compileCache: warm` (docker only, and only with the warm-up
launch) keeps its compile caches from its warm-up launch in a docker volume, so its scored launches start with them.
It also gets `CUDA_CACHE_PATH=/cache/cuda` and `CUDA_CACHE_MAXSIZE=4294967296` (4 GiB), the values the server chart
sets for `compileCache.mode` `node` and `shared`, so the CUDA driver's own cache of compiled kernels is kept on that
volume too; a side's own `env` overrides them. `cold`, the default, starts every replica with empty caches.
`results.md` and the notebook show each side's setting, and when the two sides differ they say so next to the
primary cases: the start-up figures then compare the two cache settings together with the two images. The setting
works in mode `levels` too.

On OpenShift, each replica is a side pod of its own in `vllm-inference` (the second one's name ends in `-2`, and both
carry the label `rhvp-compare/replica`), and the router and GuideLLM run in the runner's pod, in front of the pods'
IP addresses. Both replicas of a side run on one node: the second is pinned to the node of the first, which also keeps
the model volume, ReadWriteOnce, on one node. `scaleOut.sharedGpu` decides which GPU nodes can hold them, read from
the labels NVIDIA's GPU feature discovery puts on each node: `true` needs a node with one GPU offered as two
time-sliced shares (`timeSlicing.enabled: true` and `replicas: 2` in `charts/all/nvidia-gpu-config/values.yaml`, or
with `global.gpuOperators: reuse` in the cluster's own ClusterPolicy; the default AWS node, with its one L4, then fits;
shares from MPS do not), and `false` a node with two GPUs or more and no
GPU sharing (no time-slicing, no MPS). Either way the node must offer them to pods as `nvidia.com/gpu`, at least two:
a device plugin set to `renameByDefault: true` offers time-sliced shares as `nvidia.com/gpu.shared` instead, which
does not fit (the pattern's GPU chart sets it to `false`; with `reuse`, the cluster's ClusterPolicy decides). Before
anything changes, the runner lists the nodes of the sides' CPU type (in this mode the Job's ClusterRole also allows
`list` on nodes) and refuses the run (exit 2, `PLAN_INVALID`) when no GPU node fits, naming what each one offers; the
side pods also ask the scheduler for such a node (a required node affinity). A second replica that gets no node
within 2 minutes fails its launch. While only the first replica runs, a GPU pod from another namespace can take the
second share: if it still holds it when the second replica starts, the second replica gets no node and the launch
fails, rather than sharing the GPU with it. A GPU pod from another namespace that holds the second share before the
forced step and has ended by then still shares the GPU with the first replica, during its timed start or the surge
before the step, and that launch is scored with nothing flagged; keep other GPU work off the GPU nodes for the whole
run.
`compare.side.gpuResourceName` must be `nvidia.com/gpu`. A `ray-serve-llm` side on OpenShift mounts the live
server's `llm.yaml`, not the one-replica file the docker runner writes, so keep the server at one replica
(`server.autoscaling`, the default) for this mode, or the side's pod may add vLLM replicas of its own. The runner reads
no GPU UUIDs on OpenShift: the server
records carry no `gpus` or `gpu_uuids`, and the run's notes say which GPU share the replicas had. A pod has no
open-file setting, so before the first launch the runner raises its own soft open-file limit to its hard limit, which
GuideLLM, a child process of the runner, inherits (the router does the same); the notes give the limit, and warn when
it is below two for each request of the whole surge plus 64 (the router holds two connections for each request in
flight). A stop in this mode also takes down
the router and the second replica, so the Job's grace period is at least 420 seconds in this mode
(`compare.terminationGracePeriodSeconds` in `charts/all/notebook/values.yaml`, 300 in mode `levels`). The scale round
has run once on OpenShift, with `sharedGpu: true` on the default AWS node with its L4 offered as two time-sliced shares:
the node check passed, and the run's notes gave the runner's open-file limit as 1024, with a hard limit of 524288,
raised to 524288 ("What has not been checked for scale out" has the rest). Before that it ran on a plain Kubernetes
cluster without a GPU (kind, with GuideLLM's mock servers and GPU feature discovery's labels set by hand: one complete
run, and two stopped during the surge), in an earlier version that did not yet check the node's GPU resource or sharing
strategy or raise the runner's open-file limit.

#### Picking the surge rate

The surge tells the two images apart only at a rate that one replica cannot serve within the goals and two replicas
can. That rate depends on the sides (their server settings, such as a cap on the requests in flight), the model, the
GPU and the goals, so no default fits every run: `scaleOut.requestRate: 4` is a placeholder. To pick it:

1. Run mode `levels` once with the same sides, model, `load` token counts and `server.gpuMemoryUtilization`, with
   `load.concurrencies` that go past the point where the latencies leave the goals (for example
   `[1, 4, 8, 16, 32, 64]`).
2. In its `results.json`, each scored launch's `levels` give, per concurrency level, the requests finished per
   second (`requests_per_s`) and the first-token and between-token times (`ttft_ms`, `itl_ms`, each with `median`
   and `p90`). For each side, take the highest `requests_per_s` at which both 90th percentiles are still within
   `scaleOut.ttftMs` and `scaleOut.tpotMs`: about what one replica serves within the goals.
3. Set `scaleOut.requestRate` a little above the larger of the two sides' figures (such as 1.2 to 1.5 times it) and
   below twice the smaller.

On one GPU that both replicas share (`scaleOut.sharedGpu: true`), the second replica adds no GPU compute. It helps
only where something else limits one replica, such as a cap on the requests in flight, and even then two replicas
may serve no more than one: such a run still times the second replica's start, but its share within the goals may not
tell the sides apart. `scaleOut.surgeSeconds` must also be well above the forced step plus the second replica's start
under load; a second replica that answers only after the surge gets none of its requests (`results.md` counts those
launches).

After a run, `results.md` and the notebook say when the rate did not tell the sides apart, judged over every scored
surge of both sides: each met the goals for all of its requests (raise the rate); in each, at least half of the
requests GuideLLM judged (those that finished or failed) failed (lower it); or in each, at most 5% of them met the
goals (lower it). Fewer failed requests than that, or a share within the goals above 5% in some surge, gives no note.
A share cannot rise above 1, so when a side and its twin both met the goals for every request in about half of their
rounds or more (and the other side did not in every surge, which the first note covers), their median ratio is 1,
that side's noise floor for the share is 0, and the share gets NO VERDICT (`zero_floor`) however far apart the sides
are. `results.md` and the notebook then name each such side and say to raise `scaleOut.requestRate` to a rate that
one replica of it cannot serve within the goals.

`scripts/compare-local.sh tests/fixtures/compare-scaleout-mock.json <results folder>` runs the mode against GuideLLM's
mock servers, with no GPU. Extra settings for this mode: `REPLICA_GPUS` (one GPU id per replica, such as `0,1`, for
`scaleOut.sharedGpu: false`; by default both replicas get `GPUS`), `CPUSET` (the CPUs the runner and every container it starts may use) and
`CACHE_VOLUME` (the name prefix of the warm-cache volumes). The notebook shows the run in its section 4,
"Scale-out". That mock run, 7 rounds with twins and no warm-up, is 28 launches and 56 server starts; it took about 46
minutes on CPU. Its mock servers meet the goals for every request, so the share within the goals is 1 for every side
and twin and gets NO VERDICT (`zero_floor`): the run checks the harness, not a rate.

### What has not been checked for scale out

- Both autoscalers have added a real vLLM replica or server pod on a GPU once each, on OpenShift (4.22.18, on AWS) on
  the default node with its one NVIDIA L4 (the next bullets). Not tried: a node with several GPUs, server pods on more
  than one node, and the two layers together.
- Replicas on a share of a GPU (`server.gpuPerReplica` below 1) have started on a real GPU once, in the run on
  OpenShift below: two replicas with `gpuPerReplica: 0.5` on one L4, each engine with its share
  (`VLLM_RAY_PER_WORKER_GPUS` in the replica's `runtime_env`) in its replica's placement group. An earlier try, on one
  GPU with `gpuPerReplica: 0.5`, failed when the first replica's vLLM engine started: the engine asked Ray for a whole
  GPU for its worker, which the half-GPU placement bundle cannot hold (`Cannot schedule RayWorkerProc with the
  placement group`). The server now gives the engine its share. Before the run on OpenShift, that was checked on CPU
  only: with Ray 2.60.0's Ray Serve LLM code, a Ray node with one GPU in name only, and a stand-in for vLLM's engine
  process, the same error came back without the setting and the worker was placed with it.
- Ray Serve's autoscaling in the pod has run once on OpenShift, with the half-GPU setup of "Inside the pod" (1 to 2
  replicas, `gpuPerReplica: 0.5`, `gpu_memory_utilization: 0.4`, `targetOngoingRequests: 4`) and 32 clients sending
  requests at once. The `rhvp-scale` lines showed the decision (`target`) and, 85 seconds later, 2 running replicas;
  `rhvp_status.py` showed `LLMServer:qwen2_5-0_5b-instruct: running 2, target 2` 131 seconds after the load started.
  Both replicas answered requests, all 1,792 requests were answered, and the pod was still Ready at the end, with no
  restart. With two replicas the GPU had 19,286 MiB of its 23,034 MiB in use. Not seen there: Ray Serve removing the
  second replica (the run ended before its downscale delay), the GPU check at start refusing too few GPUs (it passed),
  and the comparison reading these lines from Ray's JSON log records (unit tests only). Before that run, it was
  checked on CPU only, in the pattern's server image, with a stand-in Ray Serve app whose replicas take 20 seconds to
  start, scaling from 1 to 2: the `rhvp-scale` lines showed the decision and then 2 running replicas, the app stayed
  RUNNING, the ready file stayed, every request was answered, and `rhvp_status.py` printed the counts.
- Keda mode has run once on OpenShift, turned on in a running install on the default AWS node, with
  `gpu_memory_utilization` 0.4 and time-slicing offering the L4 as two shares: the node then had `nvidia.com/gpu`
  allocatable 2 and GPU feature discovery's labels `nvidia.com/gpu.replicas` 2, `nvidia.com/gpu.sharing-strategy`
  `time-slicing` and `nvidia.com/gpu.product` `NVIDIA-L4-SHARED`. Red Hat's operator installed
  (`custom-metrics-autoscaler.v2.19.0-4`), the `keda-config` app was Synced and Healthy with the KedaController
  reporting KEDA 2.19.0 installed, and the ScaledObject turned Ready. Under 32 clients sending requests at once, the
  trigger's query answered 24 waiting requests and the autoscaler had asked for a second pod by 35 seconds after the
  load started (checked about every 17 seconds); the second pod was Ready on the same GPU node by 272 seconds after the
  load started and answered on its own address; all 427 requests were answered; and the Deployment was back to one pod
  by 285 seconds after the load stopped. So the operator's trust in the Thanos Querier's certificate, the
  ServiceMonitor's scrape and the labels of the real metric worked there. Not checked there: the Argo CD rule that keeps
  the pause annotation and the runner's own Role (no comparison ran in keda mode), more than 2 pods, and a second GPU
  node. For the token: the scrape worked, but Ray 2.60.0 checks no token on its metrics port, so that the cluster's
  monitoring reads Secret `ray-serve-llm-metrics-token` and sends it is unchecked; so are that Argo CD keeps its first
  value, whether the value changed when keda mode was turned on in that running install (the order in which the ignore
  rule and the Secret land), and that a running pod keeps its token file when the Secret changes, which Kubernetes
  documents for a `subPath` mount (the server started with that mount). Nor has a scrape with the token run while a
  Serve app runs on a Ray build that checks the token. Before that run, keda mode's objects were checked on a plain
  Kubernetes cluster (kind) with upstream KEDA 2.19 and stand-ins for the metric and the server: the ScaledObject took
  the Deployment from 1 to 2 pods when the waiting count rose, the pause held it at 0 for a minute, and removing the
  pause brought back 1 pod. Through a Service, a new pod got none of the requests of a client with open connections;
  through the router, it got a share.
- A server pod has been seen exporting `ray_vllm_num_requests_waiting` under that name on its metrics port only under
  load, in the keda run above. Before the first request the cluster's monitoring had no series for it ("Across pods"),
  and the one scrape of the pod's metrics port before the load came back with no `ray_vllm_` lines at all; why is not
  proven. If the name or its labels differ in another release, the query answers nothing, KEDA reads that as 0, and
  the server never scales.
- `compileCache.mode` `node` and `shared` have not run on OpenShift.
- The benchmark's mode has run once on OpenShift, in its current version apart from the statistics (the pattern's own,
  from before pairbench was added), on a throwaway cluster on AWS (OpenShift 4.22.18) whose g6.2xlarge node offered
  its NVIDIA L4 as two time-sliced shares (`nvidia.com/gpu` allocatable 2, with GPU feature discovery's labels
  `nvidia.com/gpu.count` 1 and `nvidia.com/gpu.replicas` 2). Upstream vLLM v0.32.0
  (A) and v0.33.0 (B), preset `vllm-openai`, `sharedGpu: true`, 2 rounds without twins or a warm-up; 256 prompt and
  128 output tokens per request, 53.8 requests per second for 420 seconds through the router, the second replica asked
  for 30 seconds after the first request, and goals of 1000 ms to the first token and 100 ms between tokens. All 4
  scored launches completed, with no failed request. In each, the second replica answered 74 to 77 seconds after it
  was asked for, and got 42.7% to 43.1% of the surge's requests; it first got requests 105.7 (A) and 105.3 (B)
  seconds after the surge's first request (each side's median). Requests still running when the surge ended, which
  the share within the goals leaves out, were 27.8% (A) and 27.1% (B) of those sent. Every case got NO VERDICT
  (`too_few_rounds`), as 2 rounds without twins must. The rate was 1.2 times 44.8 requests per second, the highest
  rate of a levels run of the same sides in which every level, up to 64 concurrent streams, met the goals on both
  sides, so 44.8 was only a lower bound; at 53.8 the share within the goals was 4.4% on both sides (medians), and
  `results.md` said that a lower `scaleOut.requestRate` may suit these sides.
- Not run in this mode on OpenShift: twins, a warm-up launch, a `ray-serve-llm` side, `sharedGpu: false` on a node with
  two GPUs or more, a second replica left with no node (the 2-minute limit), a GuideLLM time-out, a stop, a run of the
  default length (whose length above is an estimate), the node check refusing a run (exit 2, `PLAN_INVALID`, naming what
  each GPU node offers), and the run note's warning of a low open-file limit; those last two have run only in the unit
  tests. The value of the `nvidia.com/gpu.sharing-strategy` label was read on the node of the keda run, not of this one.
  With real vLLM servers the mode has otherwise run only in an earlier version, under the earlier rule (rounds of A and
  B, no twins), with docker on one machine with one GPU: three runs of one round each, too few for any verdict. One
  completed; in it, one side's second replica answered only after the surge had ended. Two ended partial: at the rate
  they used, nearly every request missed the latency goals and some failed, so the share within the goals told the sides
  nothing, which is why "Picking the surge rate" exists. With twins, the current version has run end to end only against
  GuideLLM's mock servers: with docker, and once on a plain Kubernetes cluster without a GPU, in an earlier version of
  its OpenShift scale round ("The benchmark's scale-out mode").
- No run has used MIG devices. That `nvidia-smi`'s GPU query lists the parent GPU's UUID in a container given a MIG
  device, and that `nvidia-smi -L` lists the MIG device's own UUID under it, is from NVIDIA's documented output, not
  from a run here.

## Partner results: Eugo

On an NVIDIA DGX Spark, with empty compile caches, vLLM servers on Eugo's image start sooner than upstream vLLM as
shipped and are still sooner with plain `vllm serve` when upstream is tuned with an attention setting (both sides
loading the weights with `--safetensors-load-strategy eager`).

*Eugo's next release build against the upstream `vllm/vllm-openai` v0.33.0 image (arm64). The Eugo build runs a vLLM
development snapshot from upstream's main branch, taken after 0.33.0 branched off (it reports version 0.33.0rc1.dev391),
plus Eugo's fixes. Measured by Eugo on one NVIDIA DGX Spark shared with other jobs, with docker containers (not
OpenShift) and Qwen2.5-0.5B-Instruct, in paired rounds with an exact sign test under a pass rule set before each run.
Every run gave vLLM 12% of GPU memory, because the NVIDIA DGX Spark's GPU shares its memory with the CPU and with those
other jobs. Every start behind these results was a new container whose compile caches started empty, with the model
files already in memory and the image already on the machine. Each lead is the median of the per-round differences, so
it is not the gap between the two medians. Your hardware, model and settings will change the numbers.*

### Against upstream as shipped

Neither side was given an attention setting: each side chose its attention kernel itself, and in all three rows both
chose FlashAttention-2. Both sides got the same other settings, listed in the second column, so no row is a start with
no flags at all. In the first plain `vllm serve` row these include `--safetensors-load-strategy eager`, which is not
vLLM's default weight loading. In the second, the only engine setting is `--gpu-memory-utilization 0.12` (12% of GPU
memory; vLLM's default is 0.92, or 92%), so both sides used vLLM's default weight loading and context length. Through
this pattern's server, both sides used vLLM's default weight loading.

| How the servers ran | Set the same on both sides | Upstream median | Eugo median | Eugo answered first | Eugo sooner by (median) |
|---|---|---|---|---|---|
| Plain `vllm serve`, container start to the first streamed token | `--safetensors-load-strategy eager`, `--gpu-memory-utilization 0.12`, `--max-model-len 8192`, `--seed 0` | 131.3 s | 36.2 s | 12 of 12 rounds (p < 0.001) | 93.6 s (71%); upstream took 3.6 times as long |
| Plain `vllm serve`, container start to the first streamed token | `--gpu-memory-utilization 0.12` only (vLLM's default weight loading) | 219.4 s | 48.4 s | 12 of 12 rounds (p = 0.001) | 169.5 s (77%); upstream took 4.5 times as long |
| This pattern's Ray Serve LLM server, container start to the first answer | `gpuMemoryUtilization` 0.12 (12% of GPU memory; the pattern's default is 0.85, or 85%) and an 8,192-token context; vLLM's default weight loading; one 5-second load level at one stream | 227.2 s | 69.1 s | 8 of 8 rounds (p = 0.008) | 159.8 s (70%). Upstream's engine was started again in 1 of its 17 launches (Eugo's in none), after vLLM's start-up memory check had stopped it; that launch, in round 1, is one the results count. |

p: each run's own exact sign test. The run with only the 12% GPU memory setting reports its p Holm-corrected, as the
rule set before that run required. Through this pattern's server, the upstream side was the v0.33.0 image with
Ray 2.60.0 and this pattern's server files added, and one import line in Ray changed for vLLM 0.33.

Speed once serving, through this pattern's server against upstream as shipped (one stream):

| Measure | Upstream | Eugo | What it shows |
|---|---|---|---|
| Time to first token on short prompts, in the 8 start-up rounds above (these rounds ran versions of this pattern's server and compare mode from before the "Streamed answers" setting existed, so tokens went out in Ray Serve LLM's default 50 ms bursts, and most of each figure is the wait for the first burst) | 58.3 ms | 55.9 ms | Eugo lower in 8 of 8 rounds, by a median of 2.4 ms. A secondary measure under the rule: it describes the run and is not a finding. |
| Time between tokens, in the same rounds (with the same 50 ms bursts) | 2.91 ms | 2.97 ms | A tie. A secondary measure under the rule: it describes the run and is not a finding. The bursts make this figure lower than the real time per token, which the next row measures. |
| Time per output token with the server sending each token as it is generated (the 50 ms bursts turned off), in a separate short check (2 starts per side, in both orders) | 5.793 ms | 5.797 ms | A tie: 0.004 ms (0.1%) apart, inside the check's 0.040 ms noise bar (the largest gap between the two starts of any one server setup in the check, under a rule set before it ran). |

The time per output token is a tie, and most of it is set by the hardware here. At one stream, each output token
needs all of the model's weights read from memory once: about 0.99 GB for Qwen2.5-0.5B-Instruct.
At the NVIDIA DGX Spark's published memory bandwidth of 273 GB/s, that alone takes at least 3.6 ms of the 5.8 ms
per token, the same for both servers. The rest depends on the software and on how much of that bandwidth the GPU
reaches; in this check both servers used FlashAttention-2 for attention. The 3.6 ms is a calculation from published
figures, not a measurement.

### Against upstream tuned with an attention setting: still sooner

Upstream was given one of three attention settings; the Eugo build still chose its attention kernel itself. Plain
`vllm serve`, container start to the first streamed token; both sides loaded the weights with
`--safetensors-load-strategy eager`.

| Against upstream vLLM 0.33.0 | Upstream median | Eugo median | Eugo answered first | Eugo sooner by (median) |
|---|---|---|---|---|
| With `--attention-backend FLASHINFER` and `--attention-config '{"use_trtllm_attention": false}'` | 50.2 s | 41.1 s | 12 of 12 rounds (p = 0.001) | 10.8 s (21%) |
| With `--attention-backend TRITON_ATTN` | 51.1 s | 41.1 s | 12 of 12 rounds (p = 0.001) | 14.1 s (28%) |
| With `--attention-backend FLASHINFER` | 57.4 s | 41.1 s | 12 of 12 rounds (p = 0.001) | 17.5 s (30%) |

p: exact sign test, Holm-corrected across the three upstream settings. All three rows compare against one Eugo side,
run in the same 12 rounds, so its median is the same in each row.

Through this pattern's Ray Serve LLM server, with the same 12% GPU memory setting, context length and load as the
server row of the first table, Eugo gave its first answer sooner than upstream with `--attention-backend FLASHINFER`
and `--safetensors-load-strategy eager`. It was sooner in 8 of 8 paired rounds (p = 0.008, that run's own exact sign
test), by a median of 12.6 s (16%); the medians were 79.4 s for upstream and 66.5 s for Eugo. In that run, Eugo's side
used vLLM's default weight loading.

### Starts that succeed first time

In the tuned plain `vllm serve` runs, on the same shared machine, vLLM's start-up memory check stopped 2 of 36 upstream
first tries (2 of 38 starts counting retries) and 0 of 12 Eugo first tries, too few to show a difference by Fisher's
exact test. Through this pattern's server, the same check restarted upstream's engine in 1 of its 17 launches, and
Eugo's in none, in each of two runs: the run behind the first table's server row (in round 1) and the run against
upstream with `--attention-backend FLASHINFER`. Each restart counts in its run's start-up times. In the first table's
run with only the 12% GPU memory setting, every upstream and Eugo start succeeded on its first try (12 of 12 starts
each).

Four of the runs behind this section were repeated with a newer image of Eugo's next release build, with upstream's
images and settings unchanged. The first table's server row moved the most, from 19.7 s (8%) to 159.8 s (70%),
because its earlier run used an older Eugo image. In the tuned runs, vLLM's start-up memory check stopped 12 of 33
upstream first tries before and 2 of 36 in the repeated runs, with the same upstream image. The repeated runs ran while
other jobs loaded the machine far less, and that check stops a start when another process frees memory during it.

Not yet measured: OpenShift, a new node, `compileCache.mode: node` or `shared` on a cluster, other GPUs. Once Eugo's
next release build is out, compare mode's start-up case (`startup/first_answer_s`) can rerun these.

## Changing the model

1. In `values-global.yaml`, set:
   - `global.model.id`: the name clients use;
   - `global.model.source`: the Hugging Face repo id;
   - `global.model.revision`: the new model's Hugging Face commit, or empty for its latest version. Do not keep the
     old model's commit.
2. Push. Argo CD updates the server's ConfigMap, and the server pod restarts and downloads the new model.
3. For a gated model, load your token first ([Quick start](#quick-start), step 3, then
   `./pattern.sh make load-secrets`).

The model has to fit in the GPU's memory alongside the engine settings in the `ray-serve-llm` chart.

## Uninstall

1. Run `./pattern.sh make uninstall`. The Validated Patterns framework marks it experimental; see
   [the uninstall announcement](https://validatedpatterns.io/blog/2026-02-16-pattern-uninstall/). The Validated
   Patterns Operator and OpenShift GitOps stay installed.
2. **Delete the GPU MachineSet yourself, or AWS keeps billing for the instance.** An imperative job created it, not
   Argo CD, so uninstall does not remove it. Do this only after the uninstall, or after `gpuMachineSet: none` has
   synced; otherwise the job may create it again.
   ```sh
   oc get machinesets -n openshift-machine-api \
     -o custom-columns=NAME:.metadata.name,TYPE:.spec.template.spec.providerSpec.value.instanceType
   oc delete machineset <name-of-the-g6.2xlarge-machineset> -n openshift-machine-api
   ```
3. Check `oc get pv` for a leftover volume from the claim `vllm-inference/ray-serve-llm-models`.

With `global.gpuOperators: reuse` the pattern created no object of the cluster's Node Feature Discovery or GPU
Operator, so its apps have none of them to remove (not tried on a cluster).

## Support

Support is community best effort, through
[GitHub issues](https://github.com/eugo-inc/vllm-ray-inference-server/issues). No response time is promised.
Red Hat does not support this pattern.

## License

This repository is licensed under [Apache-2.0](LICENSE). Server code ported from Eugo is licensed under
BSD-3-Clause, Copyright (c) 2026, Eugo; those files say so in their header (see [LICENSES/](LICENSES/)). Packages
installed at build time keep their own licenses.

## Trademarks

Red Hat, Red Hat OpenShift and OpenShift are trademarks or registered trademarks of Red Hat, LLC or its
subsidiaries in the United States and other countries. vLLM and Ray are trademarks of LF Projects, LLC. PyTorch is
a trademark of The Linux Foundation. NVIDIA and CUDA are trademarks or registered trademarks of NVIDIA
Corporation. Other names are trademarks of their respective owners. They are used here only to identify the
software this pattern deploys, and their use does not imply endorsement.

## What this pattern was verified against

The first install below ran after the pattern and its namespaces were renamed. The others ran before, under its old name
`rhvp-vllm-ray-inference-server`, which shows below where the installer used it.

- **A fresh install on AWS after the rename** (November 21, 2026): a new installer-provisioned cluster with OpenShift
  4.22.18, x86_64, region us-east-1. The pattern was installed with `./pattern.sh make install` from `main` at commit
  `4e071af` with the default settings in `values-global.yaml`. The command's own health check passed, with all seven
  Argo CD applications Synced and Healthy; the MachineSet job created the g6.2xlarge node with one NVIDIA L4; the
  cluster built both images; and the server pod turned Ready and answered `GET /v1/models` and a chat completion. The
  notebook pod ran; the notebook itself was not run on this cluster. Afterwards, this cluster ran the first comparison
  on OpenShift in "What has not been checked" (mode `levels`, with this pattern's own server as side B) and the runs
  of both autoscalers in "What has not been checked for scale out"; the second and third comparisons on OpenShift
  described there ran on another throwaway cluster.
- **A fresh install on AWS** (November 2026): a new installer-provisioned compact cluster, not changed after the
  installer ran: OpenShift 4.22.18, x86_64, region us-east-1, three m5.2xlarge nodes that are both control plane and
  workers. The pattern was installed from `main` at commit `1a781d1` with the default settings in
  `values-global.yaml`.
  - `./pattern.sh make install` installed the Validated Patterns Operator 0.0.82, Red Hat OpenShift GitOps 1.21.7,
    the External Secrets Operator 1.2.1, Node Feature Discovery 4.22 and the NVIDIA GPU Operator 26.7.2. It finished
    in 30 minutes, inside its 60-minute wait, with all seven Argo CD applications (the six apps plus the clustergroup
    app `rhvp-vllm-ray-inference-server-prod`) Synced and Healthy.
  - The pattern's MachineSet job created the g6.2xlarge node with one NVIDIA L4, and the GPU Operator made it
    advertise `nvidia.com/gpu: 1`.
  - The cluster built both images itself: the x86_64 server image in about 18 minutes, the notebook image in under 2.
  - The server downloaded the model, turned Ready without a restart, and answered `GET /v1/models` and a chat
    completion through its Service. The notebook pod ran behind oauth-proxy.
  - The sample notebook ran headless inside the notebook pod against the live server, with no errors. All four
    sections produced results, the first one read from the server pod's Kubernetes status. That run used the
    notebook as it was then, with an empty second side in sections 1 and 2 that has since been removed; the code
    that measures is unchanged.
- **The AWS install before it found a bug** that the earlier checks did not: OpenShift's in-cluster builder records
  an empty `CMD []` as `/bin/sh -c null`, so the server received those words as arguments and exited. Docker builds
  do not do this, and on OpenShift Local the server pod never started, for lack of a GPU. Both Containerfiles and the
  server chart were fixed, and the tests now check for it. On that cluster, after the fix was pushed, the rebuild job
  rebuilt both images by itself, and the server came up on the rebuilt image.
- **An install on OpenShift Local** (OpenShift 4.22.14, arm64, no GPU), from a test branch that set `arch: arm64` in
  both charts: the operators, Vault and External Secrets, both in-cluster image builds (the arm64 server image in
  about 14 minutes) and the notebook pod behind its OpenShift login came up. Without a GPU the server pod stayed
  Pending, so nothing was served.
- **The aarch64 server image with docker on one NVIDIA GPU**, running as an arbitrary UID in group 0: the model
  loaded, a chat request was answered, and SIGTERM stopped the server cleanly.
- **On every change** (the tests in `tests/` and the CI workflows): the charts are rendered with Helm and
  schema-checked against the clustergroup chart's values schema, and the secrets template is checked against the
  Validated Patterns secrets schema.
- **Not checked:** OpenShift versions before 4.22; a gated model with a real Hugging Face token; the optional server
  Route; changing the model; `image.override`; an arm64 GPU node on OpenShift; other clouds and bare metal; GPUs
  other than the L4 (see [GPU support](AGENTS.md#gpu-support)); the web-console install; private forks;
  `./pattern.sh make uninstall`; `global.gpuOperators: reuse` beyond its one test in
  [Reuse the cluster's GPU operators](#reuse-the-clusters-gpu-operators).
