"""Unit tests for the inference server's config handling, status helpers,
lock files and image definition. None of them need Ray, vLLM or a GPU."""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO / "inference-server"
sys.path.insert(0, str(SERVER_DIR))

import rhvp_status  # noqa: E402
import serve_app  # noqa: E402
from serve_app import ConfigError, build_llm_config_kwargs, load_config  # noqa: E402

# The versions the notebook's baseline label names.
BASELINE = {"Ray": "2.60.0", "vLLM": "0.29.0", "PyTorch": "2.13.0"}
LOCKS = {
    "x86_64": SERVER_DIR / "requirements-x86_64.lock",
    "aarch64": SERVER_DIR / "requirements-aarch64.lock",
}

# The llm.yaml the chart renders (CONTRACT), with a placeholder revision.
CONTRACT_YAML = """\
app_name: llm
model_id: qwen2.5-0.5b-instruct
model_source: Qwen/Qwen2.5-0.5B-Instruct
model_revision: "0123456789abcdef0123456789abcdef01234567"
engine_kwargs: {max_model_len: 8192, gpu_memory_utilization: 0.85, tensor_parallel_size: 1}
accelerator_type: null
min_replicas: 1
max_replicas: 1
object_store_memory_gb: 2
http_host: 0.0.0.0
http_port: 8000
"""
REV = "0123456789abcdef0123456789abcdef01234567"


def write(tmp_path: Path, text: str, name: str = "llm.yaml") -> str:
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def contract_with(**changes) -> str:
    data = yaml.safe_load(CONTRACT_YAML)
    for key, value in changes.items():
        if value is ...:
            data.pop(key, None)
        else:
            data[key] = value
    return yaml.safe_dump(data)


# --------------------------------------------------------------------------
# load_config
# --------------------------------------------------------------------------


def test_contract_file_loads_unchanged(tmp_path):
    cfg = load_config(write(tmp_path, CONTRACT_YAML), {})
    assert cfg == {
        "app_name": "llm",
        "model_id": "qwen2.5-0.5b-instruct",
        "model_source": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_revision": REV,
        "engine_kwargs": {
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.85,
            "tensor_parallel_size": 1,
        },
        "accelerator_type": None,
        "min_replicas": 1,
        "max_replicas": 1,
        "target_ongoing_requests": None,
        "gpu_per_replica": 1,
        "object_store_memory_gb": 2,
        "http_host": "0.0.0.0",
        "http_port": 8000,
        "metrics_port": 8080,
        "stream_batching_interval_ms": 20,
    }


def test_minimal_file_gets_contract_defaults(tmp_path):
    text = "model_id: m\nmodel_source: org/m\n"
    cfg = load_config(write(tmp_path, text), {})
    assert cfg["app_name"] == "llm"
    assert cfg["model_revision"] is None
    assert cfg["engine_kwargs"] == {
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.85,
        "tensor_parallel_size": 1,
    }
    assert (cfg["min_replicas"], cfg["max_replicas"]) == (1, 1)
    assert cfg["object_store_memory_gb"] == 2
    assert (cfg["http_host"], cfg["http_port"]) == ("0.0.0.0", 8000)
    assert cfg["accelerator_type"] is None


def test_partial_engine_kwargs_merge_with_defaults(tmp_path):
    text = "model_id: m\nmodel_source: org/m\nengine_kwargs: {max_model_len: 4096, enforce_eager: true}\n"
    cfg = load_config(write(tmp_path, text), {})
    assert cfg["engine_kwargs"] == {
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.85,
        "tensor_parallel_size": 1,
        "enforce_eager": True,
    }


def test_null_max_model_len_is_left_to_vllm(tmp_path):
    cfg = load_config(write(tmp_path, contract_with(engine_kwargs={"max_model_len": None})), {})
    assert "max_model_len" not in cfg["engine_kwargs"]


@pytest.mark.parametrize("revision", ["", "   ", None])
def test_empty_revision_means_latest(tmp_path, revision):
    cfg = load_config(write(tmp_path, contract_with(model_revision=revision)), {})
    assert cfg["model_revision"] is None
    assert "revision" not in build_llm_config_kwargs(cfg)["engine_kwargs"]


def test_unquoted_numeric_revision_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="quote it"):
        load_config(write(tmp_path, contract_with(model_revision=1234567)), {})


def test_unknown_key_is_ignored_with_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="rhvp.serve"):
        cfg = load_config(write(tmp_path, CONTRACT_YAML + "route_prefix: /x\n"), {})
    assert "route_prefix" not in cfg
    assert "route_prefix" in caplog.text


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(str(tmp_path / "nope.yaml"), {})


def test_bad_yaml_and_non_mapping(tmp_path):
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(write(tmp_path, "a: [1, 2\n"), {})
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write(tmp_path, "- 1\n- 2\n"), {})


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"model_id": ...}, "model_id"),
        ({"model_source": ""}, "model_source"),
        ({"app_name": ""}, "app_name"),
        ({"min_replicas": 2, "max_replicas": 1}, "must not exceed"),
        ({"max_replicas": 0}, "max_replicas"),
        ({"min_replicas": -1}, "min_replicas"),
        ({"min_replicas": 0}, "min_replicas must be an integer >= 1"),
        ({"min_replicas": True}, "min_replicas"),
        ({"http_port": 70000}, "http_port"),
        ({"http_port": "8000"}, "http_port"),
        ({"object_store_memory_gb": 0}, "object_store_memory_gb"),
        ({"accelerator_type": ""}, "accelerator_type"),
        ({"engine_kwargs": {"gpu_memory_utilization": 0}}, "gpu_memory_utilization"),
        ({"engine_kwargs": {"gpu_memory_utilization": 1.5}}, "gpu_memory_utilization"),
        ({"engine_kwargs": {"max_model_len": 0}}, "max_model_len"),
        ({"engine_kwargs": {"max_model_len": 81.5}}, "max_model_len"),
        ({"engine_kwargs": {"tensor_parallel_size": True}}, "tensor_parallel_size"),
        ({"engine_kwargs": {"model": "x"}}, "engine_kwargs.model"),
        ({"engine_kwargs": {"served_model_name": "x"}}, "served_model_name"),
        ({"engine_kwargs": {"revision": "other"}}, "disagree"),
        ({"engine_kwargs": "not-a-map"}, "engine_kwargs"),
    ],
)
def test_invalid_values_are_rejected(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, contract_with(**changes)), {})


def test_engine_kwargs_revision_alone_becomes_model_revision(tmp_path):
    text = contract_with(model_revision=..., engine_kwargs={"revision": "abc123"})
    cfg = load_config(write(tmp_path, text), {})
    assert cfg["model_revision"] == "abc123"
    assert "revision" not in cfg["engine_kwargs"]
    assert build_llm_config_kwargs(cfg)["engine_kwargs"]["revision"] == "abc123"


# --------------------------------------------------------------------------
# Environment overrides
# --------------------------------------------------------------------------


def test_each_env_override(tmp_path):
    env = {
        "RHVP_MODEL_ID": "other-id",
        "RHVP_MODEL_SOURCE": "org/other",
        "RHVP_MODEL_REVISION": "feedface",
        "RHVP_GPU_MEMORY_UTILIZATION": "0.5",
        "RHVP_MAX_MODEL_LEN": "2048",
    }
    cfg = load_config(write(tmp_path, CONTRACT_YAML), env)
    assert cfg["model_id"] == "other-id"
    assert cfg["model_source"] == "org/other"
    assert cfg["model_revision"] == "feedface"
    assert cfg["engine_kwargs"]["gpu_memory_utilization"] == 0.5
    assert cfg["engine_kwargs"]["max_model_len"] == 2048
    assert isinstance(cfg["engine_kwargs"]["max_model_len"], int)
    assert cfg["engine_kwargs"]["tensor_parallel_size"] == 1


def test_empty_env_overrides_change_nothing(tmp_path):
    env = {name: "" for name in serve_app.ENV_OVERRIDES}
    env["RHVP_MAX_MODEL_LEN"] = "   "
    assert load_config(write(tmp_path, CONTRACT_YAML), env) == load_config(
        write(tmp_path, CONTRACT_YAML), {}
    )


def test_env_beats_file_for_engine_kwargs(tmp_path):
    cfg = load_config(write(tmp_path, CONTRACT_YAML), {"RHVP_GPU_MEMORY_UTILIZATION": "0.3"})
    assert cfg["engine_kwargs"]["gpu_memory_utilization"] == 0.3


@pytest.mark.parametrize(
    "name, value",
    [
        ("RHVP_MAX_MODEL_LEN", "8192.0"),
        ("RHVP_MAX_MODEL_LEN", "lots"),
        ("RHVP_GPU_MEMORY_UTILIZATION", "most"),
    ],
)
def test_unparsable_env_override(tmp_path, name, value):
    with pytest.raises(ConfigError, match=name):
        load_config(write(tmp_path, CONTRACT_YAML), {name: value})


def test_env_override_is_still_validated(tmp_path):
    with pytest.raises(ConfigError, match="gpu_memory_utilization"):
        load_config(write(tmp_path, CONTRACT_YAML), {"RHVP_GPU_MEMORY_UTILIZATION": "2"})


def test_new_model_source_drops_the_files_revision(tmp_path):
    cfg = load_config(write(tmp_path, CONTRACT_YAML), {"RHVP_MODEL_SOURCE": "org/other"})
    assert cfg["model_revision"] is None


def test_new_model_source_with_its_own_revision(tmp_path):
    env = {"RHVP_MODEL_SOURCE": "org/other", "RHVP_MODEL_REVISION": "beef"}
    assert load_config(write(tmp_path, CONTRACT_YAML), env)["model_revision"] == "beef"


def test_same_model_source_keeps_the_files_revision(tmp_path):
    env = {"RHVP_MODEL_SOURCE": "Qwen/Qwen2.5-0.5B-Instruct"}
    assert load_config(write(tmp_path, CONTRACT_YAML), env)["model_revision"] == REV


# --------------------------------------------------------------------------
# build_llm_config_kwargs
# --------------------------------------------------------------------------


def test_llm_config_kwargs_for_the_contract_file(tmp_path):
    kwargs = build_llm_config_kwargs(load_config(write(tmp_path, CONTRACT_YAML), {}))
    assert kwargs == {
        "model_loading_config": {
            "model_id": "qwen2.5-0.5b-instruct",
            "model_source": "Qwen/Qwen2.5-0.5B-Instruct",
        },
        "engine_kwargs": {
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.85,
            "tensor_parallel_size": 1,
            "revision": REV,
        },
        "deployment_config": {"autoscaling_config": {"min_replicas": 1, "max_replicas": 1}},
        "experimental_configs": {"stream_batching_interval_ms": 20},
    }
    # accelerator_type is omitted when null; LLMConfig's default is None.
    assert "accelerator_type" not in kwargs


def test_accelerator_type_is_passed_when_set(tmp_path):
    cfg = load_config(write(tmp_path, contract_with(accelerator_type="L4")), {})
    assert build_llm_config_kwargs(cfg)["accelerator_type"] == "L4"


def test_build_does_not_mutate_the_config(tmp_path):
    cfg = load_config(write(tmp_path, CONTRACT_YAML), {})
    build_llm_config_kwargs(cfg)
    assert "revision" not in cfg["engine_kwargs"]


def test_object_store_bytes(tmp_path):
    cfg = load_config(write(tmp_path, CONTRACT_YAML), {})
    assert serve_app.object_store_bytes(cfg) == 2 * 1024**3
    assert serve_app.object_store_bytes({"object_store_memory_gb": 0.5}) == 512 * 1024**2


# --------------------------------------------------------------------------
# Autoscaling inside the pod: replicas, target, GPU share, metrics port
# --------------------------------------------------------------------------

SCALING = {"max_replicas": 2, "target_ongoing_requests": 4, "gpu_per_replica": 0.5,
           "engine_kwargs": {"gpu_memory_utilization": 0.4}}


def test_scaling_keys_reach_ray_serve(tmp_path):
    cfg = load_config(write(tmp_path, contract_with(**SCALING)), {})
    assert (cfg["min_replicas"], cfg["max_replicas"], cfg["target_ongoing_requests"]) == (1, 2, 4)
    kwargs = build_llm_config_kwargs(cfg)
    assert kwargs["deployment_config"] == {
        "autoscaling_config": {"min_replicas": 1, "max_replicas": 2, "target_ongoing_requests": 4}}
    # One bundle per vLLM worker with half a GPU.
    assert kwargs["placement_group_config"] == {"bundle_per_worker": {"GPU": 0.5}}
    assert kwargs["engine_kwargs"]["gpu_memory_utilization"] == 0.4


@pytest.mark.parametrize("engine, share, per_worker", [({}, 0.5, "0.5"), ({"tensor_parallel_size": 1}, 0.25, "0.25")])
def test_a_shared_gpu_tells_the_engine_process_its_share(tmp_path, engine, share, per_worker):
    # vLLM 0.29.0's engine process asks Ray for VLLM_RAY_PER_WORKER_GPUS GPUs per worker (1.0 when unset), and
    # Ray Serve LLM 2.60.0 sets that only for the workers: without it on the replica, whose engine process
    # inherits the replica's environment, a worker asks for a whole GPU and a bundle of the share cannot hold it.
    cfg = load_config(write(tmp_path, contract_with(gpu_per_replica=share, engine_kwargs=engine)), {})
    kwargs = build_llm_config_kwargs(cfg)
    assert kwargs["runtime_env"] == {"env_vars": {"VLLM_RAY_PER_WORKER_GPUS": per_worker}}
    assert float(kwargs["runtime_env"]["env_vars"]["VLLM_RAY_PER_WORKER_GPUS"]) == \
        kwargs["placement_group_config"]["bundle_per_worker"]["GPU"]


def test_defaults_add_no_new_llm_config_keys(tmp_path):
    kwargs = build_llm_config_kwargs(load_config(write(tmp_path, CONTRACT_YAML), {}))
    assert "placement_group_config" not in kwargs
    assert "runtime_env" not in kwargs
    assert kwargs["deployment_config"] == {"autoscaling_config": {"min_replicas": 1, "max_replicas": 1}}


def test_target_alone_is_passed_with_one_replica(tmp_path):
    cfg = load_config(write(tmp_path, contract_with(target_ongoing_requests=2.5)), {})
    assert build_llm_config_kwargs(cfg)["deployment_config"]["autoscaling_config"]["target_ongoing_requests"] == 2.5


@pytest.mark.parametrize(
    "changes, message",
    [
        # Ray Serve LLM's own default target is 10^9 ongoing requests: the count would never grow.
        ({"max_replicas": 2}, "target_ongoing_requests must be set when max_replicas is above 1"),
        ({"min_replicas": 2, "max_replicas": 2}, "target_ongoing_requests must be set"),
        ({"target_ongoing_requests": 0}, "target_ongoing_requests must be null or a number above 0"),
        ({"target_ongoing_requests": -1}, "target_ongoing_requests"),
        ({"target_ongoing_requests": True}, "target_ongoing_requests"),
        ({"target_ongoing_requests": "4"}, "target_ongoing_requests"),
        ({"gpu_per_replica": 0}, "gpu_per_replica must be null or a number above 0"),
        ({"gpu_per_replica": "0.5"}, "gpu_per_replica must be null or a number"),
        ({"gpu_per_replica": True}, "gpu_per_replica"),
        ({"gpu_per_replica": 1.5}, "must be at most 1 for a replica with one worker"),
        ({"gpu_per_replica": 1, "engine_kwargs": {"tensor_parallel_size": 2}},
         r"must equal tensor_parallel_size times pipeline_parallel_size \(2\)"),
        ({"gpu_per_replica": 0.5, "engine_kwargs": {"pipeline_parallel_size": 2}}, r"\(2\)"),
        ({"engine_kwargs": {"pipeline_parallel_size": 0}}, "pipeline_parallel_size must be an integer"),
        ({"max_replicas": 2, "target_ongoing_requests": 4, "gpu_per_replica": 0.5},
         r"gpu_memory_utilization \(0.85\) must be at most gpu_per_replica \(0.5\) minus 0.025"),
        # At the full share a later replica does not fit: it needs a little memory before vLLM's check.
        ({"max_replicas": 2, "target_ongoing_requests": 4, "gpu_per_replica": 0.5,
          "engine_kwargs": {"gpu_memory_utilization": 0.5}}, "must be at most gpu_per_replica"),
        ({"max_replicas": 3, "target_ongoing_requests": 4, "gpu_per_replica": 0.3,
          "engine_kwargs": {"gpu_memory_utilization": 0.28}}, r"must be at most gpu_per_replica \(0.3\) minus 0.025"),
        # A quarter each: 0.95 of the share (0.2375) leaves 0.05 of the GPU for four replicas' CUDA contexts.
        ({"max_replicas": 4, "target_ongoing_requests": 2, "gpu_per_replica": 0.25,
          "engine_kwargs": {"gpu_memory_utilization": 0.2375}}, r"when up to 4 replicas share a GPU"),
        ({"metrics_port": 8000}, "metrics_port must be an integer in 1..65535 other than http_port"),
        ({"metrics_port": 0}, "metrics_port"),
        ({"metrics_port": "8080"}, "metrics_port"),
    ],
)
def test_invalid_scaling_values_are_rejected(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, contract_with(**changes)), {})


def test_share_with_one_replica_keeps_the_memory_setting(tmp_path):
    # One replica alone on the GPU: its 0.85 fits, whatever share Ray books for it.
    cfg = load_config(write(tmp_path, contract_with(gpu_per_replica=0.5)), {})
    assert cfg["gpu_per_replica"] == 0.5
    assert build_llm_config_kwargs(cfg)["placement_group_config"] == {"bundle_per_worker": {"GPU": 0.5}}


def test_memory_env_override_is_checked_against_the_share(tmp_path):
    path = write(tmp_path, contract_with(max_replicas=2, target_ongoing_requests=4, gpu_per_replica=0.5))
    with pytest.raises(ConfigError, match="must be at most gpu_per_replica"):
        load_config(path, {})
    assert load_config(path, {"RHVP_GPU_MEMORY_UTILIZATION": "0.45"})["engine_kwargs"]["gpu_memory_utilization"] == 0.45
    assert load_config(path, {"RHVP_GPU_MEMORY_UTILIZATION": "0.475"})["engine_kwargs"]["gpu_memory_utilization"] == 0.475


@pytest.mark.parametrize(
    "engine, share, expected",
    [
        ({}, None, 1),
        ({"tensor_parallel_size": 2}, None, 2),
        ({"tensor_parallel_size": 2}, 2, 2),
        ({"tensor_parallel_size": 2, "pipeline_parallel_size": 2}, None, 4),
        ({"tensor_parallel_size": 1}, 0.25, 0.25),
    ],
)
def test_gpu_per_replica_defaults_to_one_gpu_per_worker(tmp_path, engine, share, expected):
    changes = {"engine_kwargs": engine}
    if share is not None:
        changes["gpu_per_replica"] = share
    cfg = load_config(write(tmp_path, contract_with(**changes)), {})
    assert cfg["gpu_per_replica"] == expected
    whole = expected >= 1
    assert ("placement_group_config" in build_llm_config_kwargs(cfg)) is not whole


@pytest.mark.parametrize(
    "changes, ray_gpus, short",
    [
        ({}, 1, False),
        ({}, 0, True),
        (SCALING, 1, False),
        ({"max_replicas": 4, "target_ongoing_requests": 8}, 4, False),
        ({"max_replicas": 4, "target_ongoing_requests": 8}, 2, True),
        ({"engine_kwargs": {"tensor_parallel_size": 2}, "max_replicas": 2, "target_ongoing_requests": 8}, 2, True),
    ],
)
def test_gpu_shortfall(tmp_path, changes, ray_gpus, short):
    cfg = load_config(write(tmp_path, contract_with(**changes)), {})
    message = serve_app.gpu_shortfall(cfg, ray_gpus)
    assert (message is not None) is short
    if short:
        assert f"more than the {ray_gpus:g} GPUs Ray sees" in message


def test_ray_init_arguments(tmp_path):
    cfg = load_config(write(tmp_path, CONTRACT_YAML), {})
    assert serve_app.ray_init_kwargs(cfg) == {
        "address": "local", "object_store_memory": 2 * 1024**3, "_metrics_export_port": 8080}
    cfg = load_config(write(tmp_path, contract_with(metrics_port=9090)), {})
    assert serve_app.ray_init_kwargs(cfg)["_metrics_export_port"] == 9090


def test_poll_interval(tmp_path):
    assert serve_app.poll_interval_s(load_config(write(tmp_path, CONTRACT_YAML), {})) == 10.0
    assert serve_app.poll_interval_s(load_config(write(tmp_path, contract_with(**SCALING)), {})) == 1.0
    fixed = contract_with(min_replicas=2, max_replicas=2, target_ongoing_requests=4, gpu_per_replica=0.5,
                          engine_kwargs={"gpu_memory_utilization": 0.4})
    assert serve_app.poll_interval_s(load_config(write(tmp_path, fixed), {})) == 10.0


def test_chart_defaults_are_the_servers():
    """The chart writes a key into llm.yaml only when it differs from the server's default
    (templates/configmap.yaml); the two defaults must be the same values."""
    values = yaml.safe_load((REPO / "charts/all/ray-serve-llm/values.yaml").read_text())["server"]
    defaults = serve_app.DEFAULTS
    assert values["autoscaling"]["minReplicas"] == defaults["min_replicas"]
    assert values["autoscaling"]["maxReplicas"] == defaults["max_replicas"]
    assert values["autoscaling"]["targetOngoingRequests"] is defaults["target_ongoing_requests"] is None
    # gpu_per_replica null means one GPU per worker; the chart's default has one worker.
    assert values["engineKwargs"]["tensor_parallel_size"] == 1 and values["gpuPerReplica"] == 1
    assert values["metricsPort"] == defaults["metrics_port"] == 8080
    assert values["streamBatchingIntervalMs"] == defaults["stream_batching_interval_ms"] == 20
    template = (REPO / "charts/all/ray-serve-llm/templates/configmap.yaml").read_text()
    assert "(ne (float64 $share) 1.0)" in template and "(ne (float64 $metrics) 8080.0)" in template
    assert "(eq (float64 $interval) 20.0)" in template
    assert "rhvp_scale.py" in re.search(r"^COPY .*serve_app\.py.*$", CONTAINERFILE, re.M).group(0)


# --------------------------------------------------------------------------
# How Ray Serve LLM sends a streamed answer (stream_batching_interval_ms)
# --------------------------------------------------------------------------

STREAM_VAR = "RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS"
STREAM_REFUSAL = "stream_batching_interval_ms must be null, 0, or a number of milliseconds from 0.001 to 60000"
INTERVAL_VAR = "RHVP_STREAM_BATCHING_INTERVAL_MS"


def test_stream_interval_default_writes_every_20_ms(tmp_path):
    """20 ms is the default: Ray Serve LLM's Batcher then writes what has arrived every 20 ms (one Ray message per
    write, not per token), and the last write as soon as the answer ends."""
    assert serve_app.DEFAULTS["stream_batching_interval_ms"] == 20
    cfg = load_config(write(tmp_path, "model_id: m\nmodel_source: org/m\n"), {})
    assert cfg["stream_batching_interval_ms"] == 20
    assert build_llm_config_kwargs(cfg)["experimental_configs"] == {"stream_batching_interval_ms": 20}


@pytest.mark.parametrize("value", [0, 0.0])
def test_stream_interval_zero_still_sends_each_token_at_once(tmp_path, value):
    """0 stays a valid setting and reaches Ray Serve LLM as 0 (not dropped as falsy, not replaced by the default):
    its Batcher then passes each token on as vLLM yields it."""
    cfg = load_config(write(tmp_path, contract_with(stream_batching_interval_ms=value)), {})
    assert cfg["stream_batching_interval_ms"] == 0
    assert build_llm_config_kwargs(cfg)["experimental_configs"] == {"stream_batching_interval_ms": 0}
    cfg = load_config(write(tmp_path, CONTRACT_YAML), {INTERVAL_VAR: "0"})
    assert build_llm_config_kwargs(cfg)["experimental_configs"] == {"stream_batching_interval_ms": 0}


@pytest.mark.parametrize("value", [0, 0.0, 0.001, 1, 12.5, 50, 1000, 60000])
def test_stream_interval_reaches_ray_serve_llm(tmp_path, value):
    cfg = load_config(write(tmp_path, contract_with(stream_batching_interval_ms=value)), {})
    assert cfg["stream_batching_interval_ms"] == value
    assert build_llm_config_kwargs(cfg)["experimental_configs"] == {"stream_batching_interval_ms": value}


def test_null_stream_interval_leaves_ray_serve_llm_its_own_setting(tmp_path):
    """null passes no key: Ray Serve LLM then reads its own variable (50 ms when unset)."""
    cfg = load_config(write(tmp_path, contract_with(stream_batching_interval_ms=None)), {})
    assert cfg["stream_batching_interval_ms"] is None
    assert "experimental_configs" not in build_llm_config_kwargs(cfg)


@pytest.mark.parametrize("value", [-1, -0.5, "50", "", "null", True, False, float("nan"), float("inf"),
                                   float("-inf"), [0], {"ms": 0},
                                   # Below 0.001 or above 60000: the chart would write some of these in exponent
                                   # form (1e-7, 1e+21), which the YAML reader takes as text.
                                   1e-7, 0.0005, 60000.5, 1e21, 10**400])
def test_invalid_stream_interval_is_rejected(tmp_path, value):
    with pytest.raises(ConfigError, match=STREAM_REFUSAL):
        load_config(write(tmp_path, contract_with(stream_batching_interval_ms=value)), {})


def test_ray_serve_llms_variable_does_not_change_the_config(tmp_path):
    """Ray Serve LLM's own variable does not change the config: the key overrides it inside Ray Serve LLM."""
    cfg = load_config(write(tmp_path, CONTRACT_YAML), {STREAM_VAR: "50"})
    assert cfg["stream_batching_interval_ms"] == 20
    assert serve_app.RAY_STREAM_INTERVAL_VAR == STREAM_VAR


@pytest.mark.parametrize(
    "raw, expected",
    [("null", None), ("NULL", None), (" Null ", None), ("12.5", 12.5), ("50", 50), ("0", 0), ("0.001", 0.001)],
)
def test_stream_interval_env_override_beats_the_file(tmp_path, raw, expected):
    """RHVP_STREAM_BATCHING_INTERVAL_MS replaces the file's value, as on a comparison side reading the live
    server's ConfigMap; null leaves Ray Serve LLM its own setting."""
    cfg = load_config(write(tmp_path, contract_with(stream_batching_interval_ms=50)), {INTERVAL_VAR: raw})
    assert cfg["stream_batching_interval_ms"] == expected
    kwargs = build_llm_config_kwargs(cfg)
    if expected is None:
        assert "experimental_configs" not in kwargs
    else:
        assert kwargs["experimental_configs"] == {"stream_batching_interval_ms": expected}


@pytest.mark.parametrize("raw", ["", "  "])
def test_empty_stream_interval_env_override_is_ignored(tmp_path, raw):
    cfg = load_config(write(tmp_path, contract_with(stream_batching_interval_ms=50)), {INTERVAL_VAR: raw})
    assert cfg["stream_batching_interval_ms"] == 50


def test_stream_interval_env_override_must_be_a_number_or_null(tmp_path):
    with pytest.raises(ConfigError, match=f"{INTERVAL_VAR}='fifty' is not a valid number of milliseconds or null"):
        load_config(write(tmp_path, CONTRACT_YAML), {INTERVAL_VAR: "fifty"})


@pytest.mark.parametrize("raw", ["-1", "nan", "inf", "1e-7", "60001"])
def test_stream_interval_env_override_is_range_checked(tmp_path, raw):
    with pytest.raises(ConfigError, match=STREAM_REFUSAL):
        load_config(write(tmp_path, CONTRACT_YAML), {INTERVAL_VAR: raw})


@pytest.mark.parametrize("raw", ["", "  ", "fifty", "50ms"])
def test_ray_serve_llms_variable_must_be_a_number(tmp_path, raw):
    """Ray Serve LLM reads its variable with float() when it is imported and fails on anything else, so the
    server refuses it before it says anything about the interval."""
    with pytest.raises(ConfigError, match=f"{STREAM_VAR}={raw!r} is not a number: Ray Serve LLM fails to import"):
        load_config(write(tmp_path, CONTRACT_YAML), {STREAM_VAR: raw})


@pytest.mark.parametrize("raw", [" 50 ", "0", "12.5", "1e3"])
def test_ray_serve_llms_variable_accepts_what_float_accepts(tmp_path, raw):
    assert load_config(write(tmp_path, CONTRACT_YAML), {STREAM_VAR: raw})["stream_batching_interval_ms"] == 20


@pytest.mark.parametrize(
    "env, interval, text",
    [
        ({}, 0, "stream_batching_interval_ms=0"),
        ({}, 20, "stream_batching_interval_ms=20"),
        ({STREAM_VAR: "50"}, 12.5, "stream_batching_interval_ms=12.5"),
        ({}, None, f"stream_batching_interval_ms=null: Ray Serve LLM's own setting ({STREAM_VAR}=unset, so 50)"),
        ({STREAM_VAR: "50.0"}, None, f"({STREAM_VAR}=50.0)"),
        ({STREAM_VAR: " 20 "}, None, f"({STREAM_VAR}=20)"),
    ],
)
def test_stream_interval_start_line(env, interval, text):
    assert text in serve_app.stream_interval_text({"stream_batching_interval_ms": interval}, env)


@pytest.mark.parametrize(
    "env, interval, warned",
    [
        ({}, 0, False),
        ({STREAM_VAR: "0e0"}, 0, False),
        ({STREAM_VAR: "0"}, 0, False),
        ({STREAM_VAR: "0.0"}, 0, False),
        ({STREAM_VAR: "12.5"}, 12.5, False),
        ({STREAM_VAR: "50"}, None, False),
        ({STREAM_VAR: "50"}, 0, True),
        ({STREAM_VAR: " 50 "}, 12.5, True),
        ({STREAM_VAR: "1e3"}, 0, True),
    ],
)
def test_stream_interval_note_when_ray_serve_llms_variable_is_overridden(env, interval, warned):
    note = serve_app.stream_interval_note({"stream_batching_interval_ms": interval}, env)
    assert (note is not None) is warned
    if warned:
        assert note.startswith(f"{STREAM_VAR}={env[STREAM_VAR].strip()} is set")
        assert f"stream_batching_interval_ms ({interval:g}) overrides it" in note
        assert "set stream_batching_interval_ms to null to use the variable" in note


# --------------------------------------------------------------------------
# Replica counts and the rhvp-scale lines
# --------------------------------------------------------------------------

LLM = "LLMServer:qwen2_5-0_5b-instruct"
INGRESS = "OpenAiIngress"


def _serve(apps):
    """A serve.status() result: {app: {deployment: {replica state: count}}}."""
    return SimpleNamespace(
        proxies={"n1": object()},
        applications={
            app: SimpleNamespace(
                status="RUNNING",
                deployments={name: SimpleNamespace(replica_states=dict(states)) for name, states in deps.items()},
            )
            for app, deps in apps.items()
        },
    )


def _details(app, targets):
    return {"applications": {app: {"deployments": {name: {"target_num_replicas": n} for name, n in targets.items()}}}}


def test_replica_counts_use_the_controllers_target():
    status = _serve({"llm": {LLM: {"RUNNING": 1, "STARTING": 1}, INGRESS: {_Enum("RUNNING"): 1}}})
    assert serve_app.replica_counts(status, _details("llm", {LLM: 2, INGRESS: 1}), "llm") == {
        LLM: {"target": 2, "running": 1}, INGRESS: {"target": 1, "running": 1}}
    # Without the details (private API unavailable): starting plus running replicas.
    assert serve_app.replica_counts(status, None, "llm")[LLM] == {"target": 2, "running": 1}
    stopping = _serve({"llm": {LLM: {"RUNNING": 1, "STOPPING": 1}}})
    assert serve_app.replica_counts(stopping, {"applications": {}}, "llm")[LLM] == {"target": 1, "running": 1}
    assert serve_app.replica_counts(status, None, "other") == {}
    assert serve_app.replica_counts(SimpleNamespace(proxies={}, applications={}), None, "llm") == {}


def test_scale_lines_order_and_shape():
    import rhvp_scale

    before = {LLM: {"target": 1, "running": 1}, INGRESS: {"target": 1, "running": 1}}
    after = {LLM: {"target": 2, "running": 2}, INGRESS: {"target": 1, "running": 1}}
    lines = serve_app.scale_lines("llm", before, after, ts=1794551388.5)
    assert [json.loads(line) for line in lines] == [
        {"event": "rhvp-scale", "ts": 1794551388.5, "app": "llm", "deployment": LLM, "from": 1, "to": 2,
         "reason": "target"},
        {"event": "rhvp-scale", "ts": 1794551388.5, "app": "llm", "deployment": LLM, "from": 1, "to": 2,
         "reason": "running"},
    ]
    assert all(line.startswith(rhvp_scale.MARKER) for line in lines)
    assert serve_app.scale_lines("llm", after, after) == []
    # A deployment that appears or goes counts 0 on the other side.
    gone = serve_app.scale_lines("llm", {"B": {"target": 1, "running": 1}}, {"A": {"target": 1, "running": 0}}, ts=1.0)
    assert [(json.loads(l)["deployment"], json.loads(l)["reason"], json.loads(l)["to"]) for l in gone] == [
        ("A", "target", 1), ("B", "target", 0), ("B", "running", 0)]


def test_scale_watch_starts_quietly_and_logs_each_change():
    emitted = []
    watch = serve_app.ScaleWatch("llm", emit=emitted.append)
    one = _serve({"llm": {LLM: {"RUNNING": 1}}})
    assert watch.update(one, _details("llm", {LLM: 1}), ts=10.0) == []
    assert watch.update(one, _details("llm", {LLM: 1}), ts=11.0) == []
    deciding = watch.update(_serve({"llm": {LLM: {"RUNNING": 1, "STARTING": 1}}}), _details("llm", {LLM: 2}), ts=12.0)
    started = watch.update(_serve({"llm": {LLM: {"RUNNING": 2}}}), _details("llm", {LLM: 2}), ts=40.0)
    assert [(json.loads(l)["reason"], json.loads(l)["ts"]) for l in deciding + started] == [
        ("target", 12.0), ("running", 40.0)]
    assert emitted == deciding + started
    # The app missing from one check tells nothing; the counts stay.
    assert watch.update(_serve({}), None, ts=41.0) == []
    assert watch.counts == {LLM: {"target": 2, "running": 2}}


def test_scale_watch_never_raises(caplog):
    watch = serve_app.ScaleWatch("llm", emit=lambda line: None)
    broken = SimpleNamespace(applications={"llm": SimpleNamespace(deployments={LLM: SimpleNamespace(
        replica_states={"RUNNING": "many"})})})
    with caplog.at_level(logging.WARNING, logger="rhvp.serve"):
        assert watch.update(broken, None) == []
        assert watch.update(broken, None) == []
    assert caplog.text.count("replica count check failed") == 1
    assert watch.update(_serve({"llm": {LLM: {"RUNNING": 1}}}), None) == [] and not watch.failing


def test_serve_and_watch_keeps_the_ready_file_through_a_scale_up(tmp_path, caplog):
    """The loop main() runs after serve.run: the ready file stays while Ray Serve adds a replica (the app stays
    RUNNING), and the rhvp-scale lines give the decision first, then the second running replica."""
    import rhvp_scale

    ready = str(tmp_path / "rhvp-ready")
    stop = threading.Event()
    script = [
        ({LLM: {"RUNNING": 1}}, {LLM: 1}),
        ({LLM: {"RUNNING": 1}}, {LLM: 1}),
        ({LLM: {"RUNNING": 1, "STARTING": 1}}, {LLM: 2}),
        ({LLM: {"RUNNING": 1, "STARTING": 1}}, {LLM: 2}),
        ({LLM: {"RUNNING": 2}}, {LLM: 2}),
    ]
    seen = []

    def get_status():
        states, _ = script[len(seen)]
        seen.append(Path(ready).exists())
        return _serve({"llm": states})

    def get_details():
        targets = script[len(seen) - 1][1]
        if len(seen) == len(script):
            stop.set()
        return _details("llm", targets)

    with caplog.at_level(logging.INFO, logger="rhvp.serve"):
        watch = serve_app.serve_and_watch("llm", ready, stop, 0, get_status=get_status, get_details=get_details)
    # The first check runs before the ready file is written; every later one finds it.
    assert seen == [False, True, True, True, True]
    assert Path(ready).exists()
    # The comparison's parser (notebooks/rhvp_compare/logs.py) reads these lines back; its side of the shape is
    # tested in test_scaleout_contract.py.
    events = [json.loads(line[line.index(rhvp_scale.MARKER):]) for line in caplog.text.splitlines()
              if rhvp_scale.MARKER in line]
    assert [(e["deployment"], e["from"], e["to"], e["reason"]) for e in events] == [
        (LLM, 1, 2, "target"), (LLM, 1, 2, "running")]
    assert events[0]["ts"] <= events[1]["ts"]
    assert watch.counts == {LLM: {"target": 2, "running": 2}}


# --------------------------------------------------------------------------
# Environment, ready file, status helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env, expected_env, removed",
    [
        ({"HF_TOKEN": "none"}, {}, ["HF_TOKEN"]),
        ({"HF_TOKEN": ""}, {}, ["HF_TOKEN"]),
        ({"HF_TOKEN": "hf_abc"}, {"HF_TOKEN": "hf_abc"}, []),
        ({"HF_TOKEN": " hf_abc\n"}, {"HF_TOKEN": "hf_abc"}, []),
        ({"HUGGING_FACE_HUB_TOKEN": "changeme", "X": "1"}, {"X": "1"}, ["HUGGING_FACE_HUB_TOKEN"]),
        ({}, {}, []),
    ],
)
def test_sanitize_env(env, expected_env, removed):
    env = dict(env)
    assert serve_app.sanitize_env(env) == removed
    assert env == expected_env


def test_ready_file_path():
    assert serve_app.ready_file_path({}) == "/tmp/r/rhvp-ready"
    assert serve_app.ready_file_path({"RAY_TMPDIR": "/tmp/r"}) == "/tmp/r/rhvp-ready"
    assert serve_app.ready_file_path({"RAY_TMPDIR": "/x"}) == "/x/rhvp-ready"


def test_write_and_remove_ready_file(tmp_path):
    path = str(tmp_path / "sub" / "rhvp-ready")
    serve_app.write_ready_file(path)
    assert Path(path).is_file()
    assert [p.name for p in Path(path).parent.iterdir()] == ["rhvp-ready"]  # no temp left
    serve_app.remove_ready_file(path)
    assert not Path(path).exists()
    serve_app.remove_ready_file(path)  # removing twice is fine


class _Enum:
    def __init__(self, value):
        self.value = value


def _status(proxies, apps):
    return SimpleNamespace(
        proxies=proxies,
        applications={name: SimpleNamespace(status=s) for name, s in apps.items()},
    )


@pytest.mark.parametrize(
    "status, expected",
    [
        (_status({}, {}), "NO_CONTROLLER"),
        (_status({}, {"llm": "RUNNING"}), "NO_CONTROLLER"),
        (_status({"n1": object()}, {}), "NOT_STARTED"),
        (_status({"n1": object()}, {"other": "RUNNING"}), "NOT_STARTED"),
        (_status({"n1": object()}, {"llm": "RUNNING"}), "RUNNING"),
        (_status({"n1": object()}, {"llm": _Enum("DEPLOYING")}), "DEPLOYING"),
        (_status({"n1": object()}, {"llm": _Enum("DEPLOY_FAILED")}), "DEPLOY_FAILED"),
        (_status({"n1": object()}, {"llm": None}), "UNKNOWN"),
    ],
)
def test_app_status_name(status, expected):
    assert serve_app.app_status_name(status, "llm") == expected


def test_watch_keeps_ready_file_in_step_with_status(tmp_path):
    ready = str(tmp_path / "rhvp-ready")
    serve_app.write_ready_file(ready)
    stop = threading.Event()
    seen = []
    script = ["RUNNING", "UNHEALTHY", RuntimeError("controller busy"), "RUNNING", "DEPLOYING"]

    def get_status():
        step = script[len(seen)]
        seen.append(Path(ready).exists())
        if len(seen) == len(script):
            stop.set()
        if isinstance(step, Exception):
            raise step
        return step

    serve_app.watch_ready_file(ready, stop, get_status, interval_s=0)
    # File state seen at the start of each check: present, present (RUNNING),
    # gone (after UNHEALTHY), gone (failed check leaves it), present (RUNNING).
    assert seen == [True, True, False, False, True]
    assert not Path(ready).exists()  # removed after the final DEPLOYING


def test_watch_returns_when_stopped(tmp_path):
    stop = threading.Event()
    stop.set()
    calls = []
    serve_app.watch_ready_file(str(tmp_path / "r"), stop, lambda: calls.append(1), interval_s=0)
    assert calls == []


# --------------------------------------------------------------------------
# main() without Ray
# --------------------------------------------------------------------------


def test_main_print_config_needs_no_ray(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAY_TMPDIR", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "none")
    for name in serve_app.ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    stale = tmp_path / "rhvp-ready"
    stale.write_text("old\n")
    path = write(tmp_path, CONTRACT_YAML)
    assert serve_app.main(["--config", path, "--print-config"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["llm_config"]["engine_kwargs"]["revision"] == REV
    assert out["llm_config"]["experimental_configs"] == {"stream_batching_interval_ms": 20}
    assert out["config"]["app_name"] == "llm"
    assert not stale.exists(), "a stale ready file must be removed at start"
    assert "HF_TOKEN" not in serve_app.os.environ
    assert "ray" not in sys.modules


def test_main_bad_config_exits_2(tmp_path, monkeypatch):
    monkeypatch.setenv("RAY_TMPDIR", str(tmp_path))
    assert serve_app.main(["--config", str(tmp_path / "missing.yaml")]) == 2


# Declared types of a few vLLM engine arguments, in the shapes dataclasses.fields(AsyncEngineArgs) gives them (types,
# unions and string annotations), standing in for serve_app.vllm_argument_types() where vLLM is not installed.
FAKE_VLLM_TYPES = {
    "attention_backend": "vllm.v1.attention.backends.registry.AttentionBackendEnum | None",
    "max_num_seqs": "int | None", "enforce_eager": bool,
    "enable_prefix_caching": "bool | None", "seed": int, "tokenizer": "str | None", "revision": "str | None",
    "disable_log_stats": bool, "max_model_len": "int | None", "gpu_memory_utilization": float,
    "hf_overrides": "dict[str, Any] | None", "tensor_parallel_size": int, "compilation_config": "CompilationConfig",
    "cudagraph_capture_sizes": "list[int] | None", "kv_cache_dtype": "Literal['auto', 'fp8']",
    "hf_token": "bool | str | None", "model": "str", "served_model_name": "str | list[str] | None",
    "tokens_only": bool, "distributed_executor_backend": "str | DistributedExecutorBackend | type[Executor] | None",
}


@pytest.fixture
def no_vllm(monkeypatch):
    monkeypatch.setattr(serve_app, "vllm_argument_types", lambda: None)


@pytest.fixture
def fake_vllm(monkeypatch):
    monkeypatch.setattr(serve_app, "vllm_argument_types", lambda: FAKE_VLLM_TYPES)


def _print_config(tmp_path, monkeypatch, argv):
    monkeypatch.setenv("RAY_TMPDIR", str(tmp_path))
    for name in serve_app.ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    return serve_app.main(["--config", write(tmp_path, CONTRACT_YAML), "--print-config", *argv])


@pytest.mark.parametrize("vllm", ["no_vllm", "fake_vllm"])
def test_engine_flags_among_the_programs_own_become_engine_kwargs(tmp_path, monkeypatch, capsys, request, vllm):
    """The image comparison adds a side's args after the preset's: for the ray-serve-llm preset they are vLLM
    engine flags, as a vllm-openai side takes them."""
    request.getfixturevalue(vllm)
    monkeypatch.setenv("RAY_TMPDIR", str(tmp_path))
    for name in serve_app.ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    path = write(tmp_path, CONTRACT_YAML)
    argv = ["--attention-backend", "FLASHINFER", "--config", path, "--max-num-seqs=64", "--print-config",
            "--enforce-eager", "--max-model-len", "4096", "--no-enable-prefix-caching"]
    assert serve_app.main(argv) == 0
    engine = json.loads(capsys.readouterr().out)["llm_config"]["engine_kwargs"]
    assert engine["attention_backend"] == "FLASHINFER"
    assert engine["max_num_seqs"] == 64
    assert engine["enforce_eager"] is True
    assert engine["max_model_len"] == 4096
    assert engine["enable_prefix_caching"] is False
    assert engine["gpu_memory_utilization"] == 0.85


@pytest.mark.parametrize("argv, expected", [
    ([], {}),
    (["--attention-backend", "FLASHINFER"], {"attention_backend": "FLASHINFER"}),
    (["--attention_backend=FLASHINFER"], {"attention_backend": "FLASHINFER"}),
    (["--max-num-seqs", "64", "--gpu-memory-utilization=0.5"], {"max_num_seqs": 64, "gpu_memory_utilization": 0.5}),
    (["--enforce-eager", "--max-num-seqs", "8"], {"enforce_eager": True, "max_num_seqs": 8}),
    (["--max-num-seqs", "8", "--enforce-eager"], {"max_num_seqs": 8, "enforce_eager": True}),
    (["--enforce-eager", "false"], {"enforce_eager": False}),  # by form only; with vLLM's types it is refused
    (["--no-enable-prefix-caching"], {"enable_prefix_caching": False}),
    (["--seed", "-1"], {"seed": -1}),
    (["--hf-overrides", '{"rope_scaling": {"factor": 2.0}}'], {"hf_overrides": {"rope_scaling": {"factor": 2.0}}}),
    (["--compilation-config={\"mode\": 3}"], {"compilation_config": {"mode": 3}}),
    (["--override-generation-config=temperature=0.5"], {"override_generation_config": "temperature=0.5"}),
    (["--tokenizer-mode", "auto", "--kv-cache-dtype=fp8"], {"tokenizer_mode": "auto", "kv_cache_dtype": "fp8"}),
    (["--quantization", "yes"], {"quantization": "yes"}),  # read as JSON, not YAML: "yes" stays text
    (["--code-revision", "0123"], {"code_revision": "0123"}),
    (["--revision", "1.10", "--tokenizer-revision", "1e3"], {"revision": "1.10", "tokenizer_revision": "1e3"}),
    (["--seed", "NaN", "--x", "Infinity"], {"seed": "NaN", "x": "Infinity"}),  # not JSON numbers: text
    (["--some-flag=-x"], {"some_flag": "-x"}),
])
def test_engine_flags_by_form(argv, expected):
    assert serve_app.engine_flags(argv) == expected


@pytest.mark.parametrize("argv, expected", [
    (["--attention-backend", "FLASHINFER", "--max-num-seqs", "64", "--enforce-eager", "--no-enable-prefix-caching",
      "--disable-log-stats"],
     {"attention_backend": "FLASHINFER", "max_num_seqs": 64, "enforce_eager": True, "enable_prefix_caching": False,
      "disable_log_stats": True}),
    (["--tokenizer", "123", "--revision", "1.10"], {"tokenizer": "123", "revision": "1.10"}),  # text arguments
    (["--cudagraph-capture-sizes=[1,2,4]"], {"cudagraph_capture_sizes": [1, 2, 4]}),
    (["--gpu-memory-utilization", "1", "--seed=-3"], {"gpu_memory_utilization": 1, "seed": -3}),
    (["--compilation-config", '{"mode": 3}', "--kv-cache-dtype", "fp8"],
     {"compilation_config": {"mode": 3}, "kv_cache_dtype": "fp8"}),
])
def test_engine_flags_with_vllms_types(argv, expected):
    assert serve_app.engine_flags(argv, FAKE_VLLM_TYPES) == expected


@pytest.mark.parametrize("argv, words", [
    (["--max-num-seqs", "--enforce-eager"], "'--max-num-seqs' needs a value: max_num_seqs is not a boolean"),
    (["--seed"], "'--seed' needs a value"),
    (["--no-max-num-seqs"], "'--no-max-num-seqs' needs a value"),
    (["--enforce-eager", "false"], "enforce_eager is a boolean and takes no value"),
    (["--enforce-eager=true"], "enforce_eager is a boolean and takes no value"),
    (["--atention-backend", "FLASHINFER"], "atention_backend is not a vLLM engine argument"),
    (["--print_config"], "print_config is not a vLLM engine argument"),
    (["--port", "9000"], "port is not a vLLM engine argument"),  # vLLM's OpenAI server settings
    (["--api-key", "k"], "api_key is not a vLLM engine argument"),
    (["--disable-prefix-caching"], "disable_prefix_caching is not a vLLM engine argument"),  # no aliases
    (["--max-model-len", "32k"], "max_model_len takes a whole number, got '32k'"),
    (["--max-num-seqs", "None"], "the value 'None' is not taken"),
    (["--tokenizer", "None"], "the value 'None' is not taken"),  # vllm serve reads it as no value: not "None"
    (["--tokenizer", ""], "the value '' is not taken"),
    (["--revision="], "the value '' is not taken"),
    (["--max-num-seqs", "null"], "the value 'null' is not taken"),
    (["--attention-backend", "null"], "the value 'null' is not taken"),  # JSON null would be vLLM's default
    (["--hf-overrides=null"], "the value 'null' is not taken"),
    (["--served-model-name", "x"], "engine_kwargs.served_model_name is not allowed"),
    (["--served-model-name=[\"x\"]"], "engine_kwargs.served_model_name is not allowed"),
    (["--model", "other/model"], "engine_kwargs.model is not allowed"),
    (["--tokens-only"], "tokens_only is not taken here; Ray Serve LLM gives it to vLLM's OpenAI server settings"),
    (["--disable-prefix-caching"], "for enable_prefix_caching false, give --no-enable-prefix-caching"),
    (["--no-disable-prefix-caching"], "for enable_prefix_caching true, give --enable-prefix-caching)"),
    (["--enable-log-stats"], "for disable_log_stats false, give --no-disable-log-stats"),
    # Its opposite, a true disable_log_stats, is refused too (load_config): the hint says so instead of naming it.
    (["--no-enable-log-stats"], "(a true disable_log_stats is not allowed: Ray Serve LLM's engine metrics need "
                                "vLLM's stats)"),
    (["--seed", "1.5"], "seed takes a whole number"),
    (["--seed", "NaN"], "seed takes a whole number"),
    (["--seed", "true"], "seed takes a whole number"),
    (["--gpu-memory-utilization", "most"], "gpu_memory_utilization takes a number"),
    (["--cudagraph-capture-sizes", "8"], "cudagraph_capture_sizes takes a list, given as one JSON list"),
    (["--cudagraph-capture-sizes", "1", "2"], "cudagraph_capture_sizes takes a list, given as one JSON list"),
    (["--hf-token"], "HF_TOKEN variable"),
    (["--hf-token", "hf_x"], "HF_TOKEN variable"),
])
def test_engine_flags_vllms_types_refuse(argv, words):
    with pytest.raises(serve_app.ConfigError, match=re.escape(words)):
        serve_app.engine_flags(argv, FAKE_VLLM_TYPES)


@pytest.mark.parametrize("argv, words", [
    (["stray"], "a value with no flag before it"),
    (["--max-num-seqs", "8", "9"], "'9': a value with no flag before it"),
    (["-tp", "2"], "short flags are not taken"),
    (["--enforce-eager", "-O3"], "'-O3': short flags are not taken"),
    (["---odd", "1"], "lower-case words"),
    (["--compilation-config.mode", "3"], "no dotted names"),
    (["--Max-Num-Seqs", "8"], "lower-case words"),
    (["--", "x"], "lower-case words"),
    (["--=x"], "lower-case words"),
    (["--max-num-seqs", "8", "--max-num-seqs=16"], "max_num_seqs is given more than once"),
    (["--max-num-seqs", "8", "--max_num_seqs", "16"], "max_num_seqs is given more than once"),
    (["--enable-prefix-caching", "--no-enable-prefix-caching"], "enable_prefix_caching is given more than once"),
    (["--no-enable-prefix-caching", "true"], "takes no value"),
    (["--no-enable-prefix-caching=false"], "takes no value"),
    (["--hf-token", "hf_x"], "HF_TOKEN variable"),
    (["--tokenizer", "None"], "the value 'None' is not taken"),
    (["--revision", ""], "the value '' is not taken"),
])
def test_engine_flags_it_cannot_map_are_refused(argv, words):
    for types in (None, FAKE_VLLM_TYPES):
        with pytest.raises(serve_app.ConfigError, match=re.escape(words)):
            serve_app.engine_flags(argv, types)


# Declared-type shapes of vLLM's AsyncEngineArgs fields (as dataclasses.fields gives them in vLLM 0.33.0, and as
# written at tag v0.29.0) and the kind of value each takes here.
@pytest.mark.parametrize("declared, kind", [
    (bool, "bool"), ("bool", "bool"), ("bool | None", "bool"), ("Optional[bool]", "bool"),
    ("typing.Optional[bool]", "bool"), (bool | None, "bool"),
    (int, "int"), ("int | None", "int"), (int | None, "int"), ("Optional[int]", "int"),
    (float, "number"), ("float | None", "number"),
    (str, "text"), ("str | None", "text"), (str | None, "text"),
    ("list[str]", "list"), ("list[str] | None", "list"), ("list[int] | None", "list"), ("set[str]", "list"),
    ("list[int | str] | None", "list"), ("list[Literal['model', 'worker', 'all']] | None", "list"),
    (list[int] | None, "list"),
    ("bool | str | None", "mixed"),
    ("dict[str, Any] | None", "other"), ("dict", "other"), ("Literal['auto', 'half', 'float16']", "other"),
    ("Union[Literal['auto', 'fp8'], str]", "other"), ("Optional[Literal['lazy', 'eager']]", "other"),
    ("vllm.v1.attention.backends.registry.AttentionBackendEnum | None", "other"),
    ("vllm.v1.attention.backends.registry.AttentionBackendEnum | str | None", "other"),
    ("str | list[str] | None", "list"), ("str|list[str]", "list"), ("Optional[Union[str,list[str]]]", "list"),
    ("dict[str,list[float]]|None", "other"), ("str | torch.dtype | None", "other"), ("CompilationConfig", "other"),
    ("Literal[1, 8, 16, 32]", "other"), ("Union[str, Literal['ray', 'mp'], type[Any], NoneType]", "other"),
])
def test_value_kind(declared, kind):
    assert serve_app.value_kind(declared) == kind


@pytest.mark.parametrize("vllm, argv, words", [
    ("no_vllm", ["stray"], "a value with no flag before it"),
    ("no_vllm", ["-x", "1"], "short flags are not taken"),
    ("no_vllm", ["-h"], "short flags are not taken"),
    ("no_vllm", ["--x", "-h"], "short flags are not taken"),
    ("no_vllm", ["---odd", "1"], "lower-case words"),
    ("no_vllm", ["--model", "other/model"], "engine_kwargs.model is not allowed"),
    ("no_vllm", ["--served-model-name", "x"], "engine_kwargs.served_model_name is not allowed"),
    ("no_vllm", ["--max-model-len", "lots"], "max_model_len must be a positive integer"),
    ("no_vllm", ["--seed", "1", "--seed", "2"], "seed is given more than once"),
    ("no_vllm", ["--", "--seed", "1"], "lower-case words"),
    ("fake_vllm", ["--max-num-seqs", "--enforce-eager"], "needs a value"),
    ("fake_vllm", ["--atention-backend", "FLASHINFER"], "is not a vLLM engine argument"),
    ("fake_vllm", ["--max-model-len", "32k"], "takes a whole number"),
])
def test_bad_or_forbidden_engine_flags_exit_2(tmp_path, monkeypatch, capsys, caplog, request, vllm, argv, words):
    request.getfixturevalue(vllm)
    with caplog.at_level(logging.ERROR, logger="rhvp.serve"):
        assert _print_config(tmp_path, monkeypatch, argv) == 2
    assert capsys.readouterr().out == ""
    assert any(words in record.getMessage() for record in caplog.records), caplog.text


@pytest.mark.parametrize("argv", [
    ["--hf-token=hf_secret"], ["--hf-token", "hf_secret"], ["--no-hf-token=hf_secret"], ["--api-key=secret"],
    ["--api-key", "secret"], ["--Api-Key=secret"], ["--no-api-key=secret"], ["--no-enable-prefix-caching=secret"],
])
def test_refusals_do_not_repeat_a_secret_value(argv):
    for types in (None, FAKE_VLLM_TYPES):
        if types is None and argv[0].startswith("--api-key"):
            continue  # by form only, --api-key is taken (vLLM is not there to say it is not an engine argument)
        with pytest.raises(serve_app.ConfigError) as refused:
            serve_app.engine_flags(argv, types)
        assert "secret" not in str(refused.value).replace("secrets", "")


def test_settings_ray_serve_llm_refuses_are_exit_2_before_ray_starts(tmp_path, monkeypatch, capsys, caplog, fake_vllm):
    """Ray Serve LLM 2.60.0 refuses disable_log_stats while its engine metrics are on (its default) and any
    distributed_executor_backend but "ray"; both are refused here, before Ray starts, from flags and llm.yaml."""
    for argv, words in ((["--disable-log-stats"], "engine_kwargs.disable_log_stats is not allowed"),
                        (["--distributed-executor-backend", "mp"], "distributed_executor_backend 'mp' is not allowed")):
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger="rhvp.serve"):
            assert _print_config(tmp_path, monkeypatch, argv) == 2
        assert capsys.readouterr().out == ""
        assert any(words in record.getMessage() for record in caplog.records), caplog.text
    assert _print_config(tmp_path, monkeypatch, ["--distributed-executor-backend", "ray"]) == 0
    engine = json.loads(capsys.readouterr().out)["llm_config"]["engine_kwargs"]
    assert engine["distributed_executor_backend"] == "ray"
    in_yaml = CONTRACT_YAML.replace("tensor_parallel_size: 1}", "tensor_parallel_size: 1, disable_log_stats: true}")
    assert in_yaml != CONTRACT_YAML
    with pytest.raises(serve_app.ConfigError, match="disable_log_stats is not allowed"):
        load_config(write(tmp_path, in_yaml), {})


@pytest.mark.parametrize("value", ["null", "mp", "''"])
def test_a_distributed_executor_backend_in_llm_yaml_other_than_ray_is_exit_2(tmp_path, monkeypatch, capsys, caplog,
                                                                             value):
    """Ray Serve LLM 2.60.0 refuses distributed_executor_backend whenever the key is there and is not "ray", a null
    too (get_initialization_kwargs tests the key, not its value); here that is exit 2 before Ray starts."""
    in_yaml = CONTRACT_YAML.replace("tensor_parallel_size: 1}",
                                    f"tensor_parallel_size: 1, distributed_executor_backend: {value}}}")
    assert in_yaml != CONTRACT_YAML
    with pytest.raises(serve_app.ConfigError, match="distributed_executor_backend .* is not allowed"):
        load_config(write(tmp_path, in_yaml), {})
    monkeypatch.setenv("RAY_TMPDIR", str(tmp_path))
    for name in serve_app.ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    with caplog.at_level(logging.ERROR, logger="rhvp.serve"):
        assert serve_app.main(["--config", write(tmp_path, in_yaml), "--print-config"]) == 2
    assert capsys.readouterr().out == ""
    assert any("distributed_executor_backend" in record.getMessage() for record in caplog.records), caplog.text
    # "ray" and no key at all both pass, as before.
    ray_yaml = CONTRACT_YAML.replace("tensor_parallel_size: 1}",
                                     "tensor_parallel_size: 1, distributed_executor_backend: ray}")
    assert load_config(write(tmp_path, ray_yaml), {})["engine_kwargs"]["distributed_executor_backend"] == "ray"
    assert "distributed_executor_backend" not in load_config(write(tmp_path, CONTRACT_YAML), {})["engine_kwargs"]


def test_without_vllm_the_flags_are_checked_by_form_only_and_it_says_so(tmp_path, monkeypatch, capsys, caplog,
                                                                         no_vllm):
    with caplog.at_level(logging.WARNING, logger="rhvp.serve"):
        assert _print_config(tmp_path, monkeypatch, ["--max-num-seqs", "8"]) == 0
    assert "checked by their form only" in caplog.text
    assert json.loads(capsys.readouterr().out)["llm_config"]["engine_kwargs"]["max_num_seqs"] == 8


def test_no_engine_flags_no_vllm_import(tmp_path, monkeypatch, capsys):
    def boom():
        raise AssertionError("vLLM imported with no engine flags")
    monkeypatch.setattr(serve_app, "vllm_argument_types", boom)
    assert _print_config(tmp_path, monkeypatch, []) == 0


def test_engine_flags_win_over_the_file_and_the_environment(tmp_path):
    path = write(tmp_path, CONTRACT_YAML)
    cfg = serve_app.load_config(path, {"RHVP_GPU_MEMORY_UTILIZATION": "0.7"},
                                serve_app.engine_flags(["--gpu-memory-utilization", "0.6"]))
    assert cfg["engine_kwargs"]["gpu_memory_utilization"] == 0.6
    assert serve_app.load_config(path, {"RHVP_GPU_MEMORY_UTILIZATION": "0.7"})["engine_kwargs"][
        "gpu_memory_utilization"] == 0.7


def test_an_abbreviated_own_option_is_an_engine_flag(tmp_path):
    """allow_abbrev=False: --print is not read as --print-config."""
    path = write(tmp_path, CONTRACT_YAML)
    args = serve_app._parse_args(["--config", path, "--print", "1"])
    assert args.print_config is False and args.engine_flags == ["--print", "1"]


def test_help_is_only_the_long_option(capsys):
    with pytest.raises(SystemExit) as stop:
        serve_app._parse_args(["--help"])
    assert stop.value.code == 0 and "is a vLLM engine argument" in " ".join(capsys.readouterr().out.split())
    assert serve_app._parse_args(["-h"]).engine_flags == ["-h"]


def test_rhvp_status_exit_codes_and_output(monkeypatch, capsys):
    assert rhvp_status.exit_code("RUNNING") == 0
    assert rhvp_status.exit_code("DEPLOY_FAILED") == 2
    for state in ("NO_CONTROLLER", "NOT_STARTED", "DEPLOYING", "UNHEALTHY", "DELETING"):
        assert rhvp_status.exit_code(state) == 1

    states = iter(["NO_CONTROLLER", "DEPLOYING", "RUNNING"])
    monkeypatch.setattr(rhvp_status, "check_once", lambda app, address: next(states))
    monkeypatch.setattr(rhvp_status, "replica_lines", lambda app: [])
    monkeypatch.setattr(rhvp_status, "POLL_INTERVAL_S", 0)
    assert rhvp_status.main(["--app", "llm", "--wait", "60"]) == 0
    assert capsys.readouterr().out.strip() == "RUNNING"

    monkeypatch.setattr(rhvp_status, "check_once", lambda app, address: "DEPLOYING")
    assert rhvp_status.main(["--app", "llm"]) == 1
    assert capsys.readouterr().out.strip() == "DEPLOYING"


def test_rhvp_status_prints_replica_counts_after_the_state(monkeypatch, capsys):
    monkeypatch.setattr(rhvp_status, "check_once", lambda app, address: "RUNNING")
    monkeypatch.setattr(rhvp_status, "replica_lines", lambda app: rhvp_status.count_lines(
        {LLM: {"target": 2, "running": 1}, INGRESS: {"target": 1, "running": 1}}))
    assert rhvp_status.main(["--app", "llm"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "RUNNING", f"{LLM}: running 1, target 2", f"{INGRESS}: running 1, target 1"]

    def broken(app):
        raise RuntimeError("controller busy")

    monkeypatch.setattr(rhvp_status, "replica_lines", broken)
    assert rhvp_status.main(["--app", "llm"]) == 0
    out = capsys.readouterr()
    assert out.out.splitlines() == ["RUNNING"] and "replica counts not read" in out.err
    # No Ray cluster: nothing to count.
    monkeypatch.setattr(rhvp_status, "check_once", lambda app, address: "NO_CONTROLLER")
    monkeypatch.setattr(rhvp_status, "replica_lines", lambda app: pytest.fail("must not be called"))
    assert rhvp_status.main(["--app", "llm"]) == 1
    assert capsys.readouterr().out.splitlines() == ["NO_CONTROLLER"]


def test_rhvp_status_reads_app_name_from_config(tmp_path, monkeypatch):
    monkeypatch.setenv("RHVP_CONFIG", write(tmp_path, contract_with(app_name="chat")))
    assert rhvp_status.default_app_name() == "chat"
    monkeypatch.setenv("RHVP_CONFIG", str(tmp_path / "missing.yaml"))
    assert rhvp_status.default_app_name() == "llm"


# --------------------------------------------------------------------------
# Lock files and requirements.in
# --------------------------------------------------------------------------


def _pins(path: Path) -> dict:
    pins = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)", line)
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def test_requirements_in_pins():
    text = (SERVER_DIR / "requirements.in").read_text()
    reqs = [l.strip() for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    assert reqs == ["ray[llm]==2.60.0", "cuda-toolkit[nvcc,cccl]==13.0.3"]


@pytest.mark.parametrize("arch", sorted(LOCKS))
def test_lock_matches_requirements_and_baseline(arch):
    pins = _pins(LOCKS[arch])
    ray_in = re.search(r"^ray\[llm\]==(\S+)", (SERVER_DIR / "requirements.in").read_text(), re.M)
    assert ray_in and pins["ray"] == ray_in.group(1)
    label = {"Ray": pins["ray"], "vLLM": pins["vllm"], "PyTorch": pins["torch"]}
    assert label == BASELINE
    assert {f"{k} {v}" for k, v in label.items()} == {"vLLM 0.29.0", "Ray 2.60.0", "PyTorch 2.13.0"}
    # The pip nvcc and CCCL stay on CUDA 13.0, like torch's CUDA libraries.
    assert pins["cuda-toolkit"].startswith("13.0.3")
    assert pins["nvidia-cuda-nvcc"].startswith("13.0.")
    assert pins["nvidia-cuda-cccl"].startswith("13.0.")
    assert pins["nvidia-cuda-runtime"].startswith("13.0.")


def test_image_labels_name_the_locked_versions():
    pins = _pins(LOCKS["x86_64"])
    labels = dict(re.findall(r'^\s+(?:LABEL\s+)?([a-z0-9.\-]+)="([^"]*)"', CONTAINERFILE, re.M))
    assert labels["version"] == f"ray{pins['ray']}-vllm{pins['vllm']}"
    stack = f"Ray {pins['ray']}, vLLM {pins['vllm']} and PyTorch {pins['torch']}"
    assert labels["description"].startswith(stack), labels["description"]
    assert labels["io.k8s.description"].startswith(stack), labels["io.k8s.description"]
    cuda = pins["cuda-toolkit"].rsplit(".", 1)[0]  # 13.0.3.0 -> 13.0.3
    assert re.search(rf"^FROM \S*cuda:{re.escape(cuda)}-devel-ubi9@", CONTAINERFILE, re.M)
    for name in ("description", "io.k8s.description"):
        assert f"CUDA {cuda} UBI 9 image" in labels[name], name
    # The base image's own build labels are replaced, not inherited.
    for name in ("build-date", "vcs-ref", "release", "org.opencontainers.image.revision", "cpe"):
        assert labels[name] == "", name
    assert labels["com.redhat.component"] == "vllm-ray-inference-server"


def test_both_locks_pin_the_same_versions():
    assert _pins(LOCKS["x86_64"]) == _pins(LOCKS["aarch64"])


@pytest.mark.parametrize("arch", sorted(LOCKS))
def test_lock_is_fully_hashed_and_for_glibc_2_34(arch):
    text = LOCKS[arch].read_text()
    assert f"--python-platform {arch}-manylinux_2_34" in text.splitlines()[1]
    assert "--only-binary :all:" in text and "--generate-hashes" in text
    blocks = re.split(r"\n(?=[A-Za-z0-9])", text.split("\n", 2)[2])
    for block in blocks:
        name = block.split("==", 1)[0]
        assert "--hash=sha256:" in block, f"{name} has no hash"
    assert ";" not in text, "a platform lock must not carry environment markers"


# --------------------------------------------------------------------------
# Containerfile and entrypoint.sh (static checks)
# --------------------------------------------------------------------------

CONTAINERFILE = (SERVER_DIR / "Containerfile").read_text()
ENTRYPOINT = (SERVER_DIR / "entrypoint.sh").read_text()


def test_containerfile_base_is_pinned_by_digest():
    froms = re.findall(r"^FROM\s+(\S+)", CONTAINERFILE, re.M)
    assert froms == [
        "nvcr.io/nvidia/cuda:13.0.3-devel-ubi9@sha256:"
        "c99ab53f9d1e0ba4b5817014ac398aafec516042b73e09d74fac4d2598f8f5fb"
    ]


@pytest.mark.parametrize(
    "name, value",
    [
        ("RHVP_CONFIG", "/config/llm.yaml"),
        ("HF_HOME", "/models/hf"),
        ("TRITON_CACHE_DIR", "/cache/triton"),
        ("VLLM_CACHE_ROOT", "/cache/vllm"),
        ("FLASHINFER_WORKSPACE_BASE", "/cache/flashinfer"),
        ("XDG_CACHE_HOME", "/cache/xdg"),
        ("RAY_TMPDIR", "/tmp/r"),
        ("CUDA_HOME", "/usr/local/cuda"),
        ("HOME", "/opt/app-root/home"),
        ("USER", "rhvp"),
        ("LOGNAME", "rhvp"),
        ("RAY_USAGE_STATS_ENABLED", "0"),
        ("VLLM_NO_USAGE_STATS", "1"),
        ("DO_NOT_TRACK", "1"),
        ("RAYLLM_ENABLE_REQUEST_PROMPT_LOGS", "0"),
    ],
)
def test_containerfile_env(name, value):
    assert re.search(rf"^\s*(ENV\s+)?{name}={re.escape(value)}(\s|\\|$)", CONTAINERFILE, re.M), name


def test_containerfile_install_and_runtime_settings():
    assert "--only-binary :all: --require-hashes" in CONTAINERFILE
    assert "requirements-$(uname -m).lock" in CONTAINERFILE
    assert "python3.12 -m venv /opt/app-root/venv" in CONTAINERFILE
    assert "dnf clean all" in CONTAINERFILE
    assert not re.search(r"dnf\s+(-y\s+)?(update|upgrade)\s+-y|dnf\s+-y\s+(update|upgrade)", CONTAINERFILE)
    assert re.search(r"^USER 1001$", CONTAINERFILE, re.M)
    assert re.search(r"^EXPOSE 8000$", CONTAINERFILE, re.M)
    assert 'ENTRYPOINT ["/opt/app-root/src/entrypoint.sh"]' in CONTAINERFILE
    # OpenShift's builder turns an empty `CMD []` into ["/bin/sh","-c","null"]; the server then exits on bad arguments.
    assert not re.search(r"^CMD\b", CONTAINERFILE, re.M)
    # No BuildKit-only syntax: OpenShift builds run buildah.
    assert "RUN <<" not in CONTAINERFILE and "--chmod" not in CONTAINERFILE
    # Each COPY source exists in the build context.
    for line in re.findall(r"^COPY\s+(.+)$", CONTAINERFILE, re.M):
        for src in line.split()[:-1]:
            assert (SERVER_DIR / src).is_file(), src


def test_pip_is_hash_pinned_and_installed_before_the_lock():
    text = (SERVER_DIR / "requirements-pip.lock").read_text()
    pins = re.findall(r"^pip==(\S+) \\\n\s+--hash=sha256:[0-9a-f]{64}$", text, re.M)
    assert len(pins) == 1, "requirements-pip.lock must pin exactly one pip, with its hash"
    major = int(pins[0].split(".")[0])
    # Checked against the full lock with pip 26.2.2; the venv's own pip 23.2.1 rejects a hash-locked dependency
    # that is asked for with an extra (nvidia-cutlass-dsl[cu13]) as unpinned.
    assert major >= 26, "use a pip that has been checked against the full lock"
    first = CONTAINERFILE.index("-r /opt/app-root/src/requirements-pip.lock")
    assert first < CONTAINERFILE.index('-r "$lock"')


def test_entrypoint_contract():
    assert ENTRYPOINT.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in ENTRYPOINT
    assert 'rm -f "$RAY_TMPDIR/rhvp-ready"' in ENTRYPOINT
    assert "hf_*) ;;" in ENTRYPOINT and "unset HF_TOKEN" in ENTRYPOINT
    assert ENTRYPOINT.rstrip().endswith('exec python /opt/app-root/src/serve_app.py "$@"')
    assert (SERVER_DIR / "entrypoint.sh").stat().st_mode & 0o111, "entrypoint.sh must be executable"


@pytest.mark.parametrize("name", ["serve_app.py", "rhvp_status.py"])
def test_ported_files_carry_the_license_header(name):
    first = (SERVER_DIR / name).read_text().splitlines()[0]
    assert first == (
        "# Copyright (c) 2026, Eugo. Licensed under the BSD 3-Clause License "
        "(see LICENSES/BSD-3-Clause.txt)."
    )
    assert (REPO / "LICENSES" / "BSD-3-Clause.txt").read_text().count("Copyright (c) 2026, Eugo") == 1
