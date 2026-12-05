"""vLLM backend plumbing (P5-AC1): config rules, command line, pinned chat template, log and metrics parsing.

No vLLM is needed here (it does not run on the Mac): the launcher builds a command line and parses text, and these
tests pin both down. The T4 bring-up checks the real server's behaviour (platforms/kaggle batches p5a/p5b)."""

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from llmserve import config as cfg
from llmserve import prompts
from llmserve.backends import vllm_launcher as vl

ROOT = Path(__file__).resolve().parents[1]
MODEL = cfg.ModelConfig(id="meta-llama/Llama-3.2-3B-Instruct", revision="0cb88a4f764b7a12671c53f0838cd831a0843b95",
                        role="llm_s", dtype="float16", tokenizer="meta-llama/Llama-3.2-3B-Instruct",
                        chat_template_kwargs={"date_string": "26 Jul 2024"})


def vcfg(**kw) -> cfg.VllmBackendConfig:
    return cfg.VllmBackendConfig(name="vllm", port=8131, model="configs/models/llm_s.yaml", **kw)


def opt(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


# --- config: SPEC 6.2 "Fair vLLM settings" ---------------------------------------------------------------------

def test_eager_mode_only_as_a_labelled_ablation():
    assert vcfg().enforce_eager is False  # CUDA graphs are the default
    with pytest.raises(ValidationError, match="labelled ablation"):
        vcfg(enforce_eager=True)
    with pytest.raises(ValidationError, match="labelled ablation"):
        vcfg(eager_ablation="no graphs")  # a label without eager mode is as wrong as eager without a label
    assert vcfg(enforce_eager=True, eager_ablation="eager vs graphs").enforce_eager


def test_config_rejects_unknown_keys_and_bf16_like_values():
    with pytest.raises(ValidationError):
        vcfg(repetition_penalty=1.05)  # decoding is not configurable: the launcher always serves the SPEC 4.3 values
    with pytest.raises(ValidationError):
        vcfg(quantization="fp8")


# --- command line ---------------------------------------------------------------------------------------------

def test_fp16_command_line_has_fair_settings():
    cmd = vl.build_command(vcfg(), MODEL, python="/v/bin/python", port=8131, chat_template=Path("/t/ct.jinja"))
    assert cmd[:4] == ["/v/bin/python", "-u", "-m", "vllm.entrypoints.openai.api_server"]
    assert "--enforce-eager" not in cmd  # CUDA graphs on
    assert opt(cmd, "--model") == opt(cmd, "--served-model-name") == MODEL.id  # the client sends the model id
    assert opt(cmd, "--revision") == MODEL.revision and opt(cmd, "--dtype") == "float16"
    assert opt(cmd, "--max-model-len") == "2048" and opt(cmd, "--max-num-seqs") == "256"
    assert opt(cmd, "--gpu-memory-utilization") == "0.9" and opt(cmd, "--port") == "8131"
    assert "--no-enable-prefix-caching" in cmd and "--enable-prefix-caching" not in cmd
    assert opt(cmd, "--chat-template") == "/t/ct.jinja"
    assert "--quantization" not in cmd and "--tokenizer" not in cmd  # the weights repo is its own tokenizer
    assert opt(cmd, "--tokenizer-revision") == MODEL.revision  # ... pinned at the same revision
    assert not any(a.startswith("--enable-chunked-prefill") for a in cmd)  # vLLM's default, recorded from the log
    assert "--generation-config" not in cmd  # the checkpoint's generation_config must stay unused


def test_served_decoding_is_pure_greedy_with_no_penalty():
    """P5-AC1: the decoding parameters vLLM serves by default are the SPEC 4.3 ones, whatever the checkpoint ships."""
    cmd = vl.build_command(vcfg(), MODEL, python="p", port=8131, chat_template=None)
    served = json.loads(opt(cmd, "--override-generation-config"))
    assert served == vl.DECODING == {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
                                     "repetition_penalty": 1.0}


def test_prefix_caching_chunked_prefill_and_int4_options():
    cmd = vl.build_command(vcfg(enable_prefix_caching=True, enable_chunked_prefill=False, max_num_batched_tokens=4096),
                           MODEL, python="p", port=1, chat_template=None)
    assert "--enable-prefix-caching" in cmd and "--no-enable-prefix-caching" not in cmd
    assert "--enable-chunked-prefill=false" in cmd and opt(cmd, "--max-num-batched-tokens") == "4096"
    awq = cfg.ModelConfig(id="casperhansen/llama-3.2-3b-instruct-awq", revision="272b3bd", role="llm_s_int4",
                          dtype="float16", tokenizer="meta-llama/Llama-3.2-3B-Instruct",
                          tokenizer_revision="0cb88a4f764b7a12671c53f0838cd831a0843b95")
    cmd = vl.build_command(vcfg(quantization="awq"), awq, python="p", port=1, chat_template=None)
    assert opt(cmd, "--quantization") == "awq" and opt(cmd, "--model") == awq.id
    # prompt and n_out use the official tokenizer, like every other configuration
    assert opt(cmd, "--tokenizer") == "meta-llama/Llama-3.2-3B-Instruct"
    assert opt(cmd, "--tokenizer-revision") == awq.tokenizer_revision
    assert vl.build_command(vcfg(enforce_eager=True, eager_ablation="x"), MODEL, python="p", port=1,
                            chat_template=None).count("--enforce-eager") == 1


def test_server_env_pins_the_v0_engine():
    env = vl.server_env({"HF_TOKEN": "t"})
    assert env["VLLM_USE_V1"] == "0" and env["HF_TOKEN"] == "t"


def test_exec_server_replaces_the_process_with_the_vllm_command(tmp_path, monkeypatch):
    py = tmp_path / "vbin" / "python"
    py.parent.mkdir()
    py.write_text("")
    monkeypatch.setattr(vl, "write_pinned_template", lambda root, model: tmp_path / "ct.jinja")
    seen = {}
    monkeypatch.setattr(os, "execve", lambda path, argv, env: seen.update(path=path, argv=argv, env=env))
    vl.exec_server(vcfg(python=str(py)), MODEL, tmp_path, 8131)
    assert seen["path"] == str(py) and seen["argv"][0] == str(py) and seen["env"]["VLLM_USE_V1"] == "0"
    with pytest.raises(FileNotFoundError, match="venv"):
        vl.exec_server(vcfg(python="nope/bin/python"), MODEL, tmp_path, 8131)


# --- pinned chat template (prompt parity with the HF backends) -----------------------------------------------------

LLAMA_LIKE = ('{{- bos_token }}{%- if not date_string is defined %}{%- if strftime_now is defined %}'
              '{%- set date_string = strftime_now("%d %b %Y") %}{%- else %}{%- set date_string = "OLD" %}{%- endif %}'
              '{%- endif %}Date: {{ date_string }}\n{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}')


def test_pinned_template_defeats_the_date_fallback():
    import jinja2

    env = jinja2.Environment()
    env.globals["strftime_now"] = lambda fmt: "TODAY"
    plain = env.from_string(LLAMA_LIKE).render(bos_token="<s>", messages=[])
    pinned = env.from_string(vl.pinned_chat_template(LLAMA_LIKE, {"date_string": "26 Jul 2024"})).render(
        bos_token="<s>", messages=[])
    assert "Date: TODAY" in plain and "Date: 26 Jul 2024" in pinned
    assert vl.pinned_chat_template(LLAMA_LIKE, {}) == LLAMA_LIKE  # no kwargs: unchanged


def _cached_tokenizer(repo):
    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            snapshot_download(repo, allow_patterns=prompts.TOKENIZER_FILES, local_files_only=True))
    except Exception:
        pytest.skip(f"{repo} tokenizer not in local cache")


def test_pinned_template_renders_exactly_like_the_hf_backends():
    """What vLLM will render (template file, no kwargs) == what our HF backends render (kwargs), byte for byte."""
    tok = _cached_tokenizer("unsloth/Llama-3.2-3B-Instruct")
    kw = {"date_string": "26 Jul 2024"}
    pinned = vl.pinned_chat_template(tok.chat_template, kw)
    prompt = prompts.default_prompt(ROOT)
    for src in ["Good morning.", "  The cat sat on the mat.\n", "He said: \"Hello, world!\""]:
        msgs = prompts.build_messages(src, prompt)
        assert tok.apply_chat_template(msgs, chat_template=pinned, tokenize=False,
                                       add_generation_prompt=True) == prompts.render(tok, msgs, kw)


# --- what the server reports ------------------------------------------------------------------------------------

LOG = """INFO 11-12 08:00:01 api_server.py:206] vLLM API server version 0.7.3
INFO 11-12 08:00:09 cuda.py:226] Using XFormers backend.
WARNING 11-12 08:00:12 config.py:628] awq quantization is not fully optimized yet. The speed can be slower than non-quantized models.
INFO 11-12 08:00:30 model_runner.py:1115] Loading model weights took 2.0612 GB
INFO 11-12 08:00:40 worker.py:267] the current vLLM instance can use total_gpu_memory (14.56GiB) x gpu_memory_utilization (0.90) = 13.10GiB
INFO 11-12 08:00:40 worker.py:267] model weights take 2.06GiB; non_torch_memory takes 0.05GiB; PyTorch activation peak memory takes 1.39GiB; the rest of the memory reserved for KV Cache is 9.60GiB.
INFO 11-12 08:00:40 executor_base.py:111] # cuda blocks: 5600, # CPU blocks: 1170
INFO 11-12 08:00:40 executor_base.py:116] Maximum concurrency for 2048 tokens per request: 43.75x
INFO 11-12 08:01:02 model_runner.py:1562] Graph capturing finished in 31 secs, took 0.62 GiB
INFO 11-12 08:01:02 llm_engine.py:436] init engine (profile, create kv cache, warmup model) took 52.31 seconds
INFO 11-12 08:01:03 serving_chat.py:111] Overwriting default chat sampling param with: {'repetition_penalty': 1.0, 'temperature': 0.0, 'top_p': 1.0, 'top_k': -1, 'min_p': 0.0}
"""  # noqa: E501


def test_parse_server_log():
    r = vl.parse_server_log(LOG)
    assert r["sampling_defaults"] == vl.DECODING  # the served decoding parameters, read back from the server's log
    assert r["weights_gb"] == pytest.approx(2.0612)
    assert r["cuda_graph"] == {"seconds": 31, "gib": 0.62} and r["eager_fallback_line"] is None
    assert r["init_engine_s"] == pytest.approx(52.31)
    assert any("awq quantization is not fully optimized" in ln for ln in r["kernel_lines"])
    assert any("XFormers backend" in ln for ln in r["kernel_lines"])
    assert r["gpu_blocks"] == 5600 and r["cpu_blocks"] == 1170
    assert r["max_concurrency"] == {"tokens_per_request": 2048, "x": 43.75}
    assert r["memory_gib"] == {"total_gpu": 14.56, "gpu_memory_utilization": 0.90, "budget": 13.10, "weights": 2.06,
                               "non_torch": 0.05, "activation_peak": 1.39, "kv_cache": 9.60}
    assert vl.parse_server_log("")["gpu_blocks"] is None  # absent lines stay None: nothing is guessed
    eager = vl.parse_server_log("WARNING config.py:642] CUDA graph is not supported for llama yet, fallback to the "
                                "eager mode.\n")
    assert eager["cuda_graph"] is None and eager["eager_fallback_line"] is not None


METRICS = """# HELP vllm:gpu_prefix_cache_hit_rate GPU prefix cache block hit rate.
# TYPE vllm:gpu_prefix_cache_hit_rate gauge
vllm:gpu_prefix_cache_hit_rate{model_name="m"} 0.731
vllm:gpu_cache_usage_perc{model_name="m"} 0.0421
vllm:num_requests_running{model_name="m"} 3.0
vllm:num_preemptions_total{model_name="m"} 0.0
vllm:prompt_tokens_total{model_name="m"} 81234.0
vllm:generation_tokens_total{model_name="m"} 15001.0
vllm:request_success_total{finished_reason="stop",model_name="m"} 225.0
vllm:request_success_total{finished_reason="length",model_name="m"} 0.0
vllm:cache_config_info{block_size="16",gpu_memory_utilization="0.9",num_gpu_blocks="4096",num_cpu_blocks="1170",enable_prefix_caching="True"} 1.0
"""  # noqa: E501


def test_parse_metrics():
    m = vl.parse_metrics(METRICS)
    assert m["gauges"]["gpu_prefix_cache_hit_rate"] == pytest.approx(0.731)
    assert m["gauges"]["prompt_tokens_total"] == 81234.0 and m["gauges"]["num_preemptions_total"] == 0.0
    c = m["cache_config"]
    assert c["num_gpu_blocks"] == "4096" and c["block_size"] == "16" and c["enable_prefix_caching"] == "True"
    assert m["request_success"] == {"stop": 225.0, "length": 0.0}
    assert vl.parse_metrics("")["cache_config"] is None


def test_stack_versions_unreachable_interpreter_is_empty():
    assert vl.stack_versions("/nonexistent/python") == {}
    import sys

    v = vl.stack_versions(sys.executable)
    assert "python" in v and "numpy" in v


def test_wait_gpu_idle_waits_for_the_previous_server_to_release_memory():
    readings = iter([13500.0, 9000.0, 448.0])
    sleeps = []
    assert vl.wait_gpu_idle(query=lambda i: next(readings), sleep=sleeps.append) == 448.0
    assert len(sleeps) == 2  # two polls above the limit, then idle
    assert vl.wait_gpu_idle(query=lambda i: None, sleep=sleeps.append) is None  # no nvidia-smi: nothing to wait for
    with pytest.raises(TimeoutError, match="still holds"):
        vl.wait_gpu_idle(query=lambda i: 13000.0, timeout_s=3, sleep=lambda s: None)
