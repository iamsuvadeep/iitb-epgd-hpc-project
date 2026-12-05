"""P7-AC2/AC5 plumbing: which GPU(s) each server process uses, tensor parallelism, and how a run records it.

``gpus: [i, ...]`` in a backend (or ASR) config pins that server process to those physical GPUs with
``CUDA_VISIBLE_DEVICES`` (inside, they are cuda:0..n-1). NVML indices, CUDA ordinals and ``gpu_uuids`` agree because
the runner also sets ``CUDA_DEVICE_ORDER=PCI_BUS_ID``. vLLM ``tensor_parallel_size: 2`` spans two GPUs."""

import pytest
from pydantic import ValidationError

from llmserve import config as cfg
from llmserve import runner
from llmserve.backends import vllm_launcher as vl
from tests.test_runner import repo  # noqa: F401 (fixture)
from tests.test_vllm_launcher import MODEL, opt, vcfg

SMI = ("0, Tesla T4, 550.90, GPU-aaaa\n"
       "1, Tesla T4, 550.90, GPU-bbbb\n")


def test_tensor_parallel_command_line():
    cmd = vl.build_command(vcfg(tensor_parallel_size=2), MODEL, python="p", port=1, chat_template=None)
    assert opt(cmd, "--tensor-parallel-size") == "2"
    assert "--tensor-parallel-size" not in vl.build_command(vcfg(), MODEL, python="p", port=1, chat_template=None)


def test_gpus_must_match_the_tensor_parallel_size():
    assert vcfg(tensor_parallel_size=2, gpus=[0, 1]).gpus == [0, 1]
    with pytest.raises(ValidationError, match="tensor_parallel_size"):
        vcfg(tensor_parallel_size=2, gpus=[1])
    with pytest.raises(ValidationError, match="distinct"):
        vcfg(tensor_parallel_size=2, gpus=[1, 1])
    with pytest.raises(ValidationError):
        vcfg(tensor_parallel_size=3)  # 2 x T4 is the platform


def test_pinned_hf_and_asr_backends_use_plain_cuda():
    with pytest.raises(ValidationError, match="cuda"):
        cfg.HfSequentialBackendConfig(name="hf_sequential", port=8110, model="m.yaml", device="mps", gpus=[1])
    a = cfg.AsrServerConfig(name="fake_asr", port=8200, gpus=[1], fake=cfg.FakeAsrTiming(base_ms=5))
    assert a.gpus == [1]


def test_backend_gpu_indices():
    assert runner.backend_gpu_indices(vcfg()) == [0]
    assert runner.backend_gpu_indices(vcfg(tensor_parallel_size=2)) == [0, 1]
    assert runner.backend_gpu_indices(vcfg(gpus=[1])) == [1]
    hf = cfg.HfSequentialBackendConfig(name="hf_sequential", port=8110, model="m.yaml", device="cuda", gpus=[1])
    assert runner.backend_gpu_indices(hf) == [1]
    hf0 = cfg.HfSequentialBackendConfig(name="hf_sequential", port=8110, model="m.yaml", device="cuda")
    assert runner.backend_gpu_indices(hf0) == [0]
    mps = cfg.HfSequentialBackendConfig(name="hf_sequential", port=8110, model="m.yaml", device="mps")
    assert runner.backend_gpu_indices(mps) == []


def test_child_env_pins_the_process():
    env = runner.child_env([1], base={"PATH": "/bin"})
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    env = runner.child_env([0, 1], base={"CUDA_VISIBLE_DEVICES": "0"})
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    env = runner.child_env(None, base={"PATH": "/bin"})
    assert "CUDA_VISIBLE_DEVICES" not in env and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_backend_gpus_lists_every_gpu_of_the_server():
    q = runner.parse_gpu_query(SMI)
    assert runner.backend_gpus(q, [0, 1]) == [{"index": 0, "uuid": "GPU-aaaa"}, {"index": 1, "uuid": "GPU-bbbb"}]
    assert runner.backend_gpus(q, [1]) == [{"index": 1, "uuid": "GPU-bbbb"}]
    assert runner.backend_gpus(q, []) == []


def test_schema_accepts_backend_gpus():
    from llmserve import schema

    hw = {"gpu_name": "Tesla T4", "gpu_count": 2, "driver": "x", "cuda": "12", "cpu": "x", "memory_gb": 30,
          "gpu_uuids": ["GPU-aaaa", "GPU-bbbb"], "backend_gpu": {"index": 1, "uuid": "GPU-bbbb"},
          "backend_gpus": [{"index": 1, "uuid": "GPU-bbbb"}],
          "asr_gpus": [{"index": 0, "uuid": "GPU-aaaa"}]}
    assert schema.Hardware.model_validate(hw).backend_gpus[0].uuid == "GPU-bbbb"


def test_gpu_summary_per_device_validates(tmp_path):
    import csv

    from llmserve import schema
    from llmserve.telemetry import gpu

    p = tmp_path / "gpu.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=gpu.COLUMNS)
        w.writeheader()
        for k in range(4):
            for d, clk in ((0, 600), (1, 900)):
                w.writerow({"t_ns": k * 100_000_000, "source": "nvml", "device": d, "sm_clock_mhz": clk})
    s = gpu.summarize_csv(p, devices=["0", "1"])
    s["per_device"] = {d: gpu.summarize_csv(p, devices=[d]) for d in ("0", "1")}
    m = schema.GpuSummary.model_validate(s)
    assert m.sm_clock_mean_mhz == 750 and m.per_device["1"].sm_clock_mean_mhz == 900


def test_mps_run_refuses_to_start_without_a_daemon(repo, monkeypatch):  # noqa: F811
    from llmserve import config as c

    e = repo / "configs" / "experiments" / "e.yaml"
    (repo / "configs" / "experiments" / "m.yaml").write_text(
        e.read_text().split("sweep:")[0].replace("exp_id: it-fake", "exp_id: it-mps") + "mps: true\n")
    exp = c.load_experiment(repo / "configs" / "experiments" / "m.yaml")
    monkeypatch.setattr(runner, "mps_running", lambda: False)
    with pytest.raises(RuntimeError, match="MPS"):
        runner.run_once(exp, repeat=0, log=lambda s: None)
    assert not (repo / "results" / "it-mps").exists()  # no run directory left behind
    monkeypatch.setattr(runner, "mps_running", lambda: True)
    rd, _ = runner.run_once(exp, repeat=0, log=lambda s: None)
    import json

    assert "CUDA MPS on" in json.loads((rd / "meta.json").read_text())["notes"]
