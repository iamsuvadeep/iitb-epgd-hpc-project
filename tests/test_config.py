"""Config loader validates experiment YAML and rejects unknown keys (P1-AC7)."""

from pathlib import Path

import pytest

from llmserve import config as cfg

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "configs" / "experiments").rglob("*.yaml"))


REPLAYS = [p for p in EXAMPLES if "service_time_exp" in cfg.read_yaml(p)]  # trace-replay configs (SPEC 7.5)
RUNS = [p for p in EXAMPLES if p not in REPLAYS]


def test_example_configs_exist_for_fake_backend():
    fake = [p for p in RUNS if cfg.load_experiment(p).backend.name == "fake"]
    assert len(fake) >= 1


@pytest.mark.parametrize("path", RUNS, ids=lambda p: p.name)
def test_every_example_experiment_loads(path):
    e = cfg.load_experiment(path)
    assert e.prompt.max_new_tokens == 256 and e.prompt.temperature == 0.0
    assert e.repeats >= 3 or e.replay_validation  # SPEC §7.1; §7.5 step 3 (b) is one run


@pytest.mark.parametrize("path", REPLAYS, ids=lambda p: p.name)
def test_every_replay_config_loads(path):
    r = cfg.load_replay(path)
    assert r.search.rel_tol <= 0.02 and r.spread.n_seeds >= 20


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "backends").glob("*.yaml")), ids=lambda p: p.name)
def test_every_backend_config_loads(path):
    """LLM backends, and (P6) the ASR server configs ``asr_*.yaml`` that live next to them (ARCH 2 layout)."""
    if path.name.startswith("asr_"):
        a = cfg.load_asr(path)
        if a.model:  # the T4 configs serve the SPEC 4.4 ASR model; a dev model only off the GPU (M1 smoke checks)
            assert cfg.load_model(ROOT / a.model).role == ("asr" if a.device == "cuda" else "dev")
    else:
        cfg.load_backend(path)


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "models").glob("*.yaml")), ids=lambda p: p.name)
def test_every_model_config_loads(path):
    cfg.load_model(path)


def test_prompt_config_loads():
    p = cfg.load_prompt(ROOT / "configs" / "prompt.yaml")
    assert len(p.few_shot) == 2
    assert p.system_prompt.startswith("You are a professional English")


# --- rejection ----------------------------------------------------------------------------------------------

def write_variant(tmp_path, text):
    src = (ROOT / "configs" / "experiments" / "p1" / "fake_example.yaml").read_text()
    p = tmp_path / "configs" / "experiments" / "x.yaml"
    p.parent.mkdir(parents=True)
    p.write_text(text(src))
    return p



@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda s: s + "\nsurprise: 1\n", "surprise"),  # unknown top-level key
        (lambda s: s.replace("repeats: 3", "repeats: 3\nrepeat: 4"), "repeat"),  # typo'd key
        (lambda s: s.replace("  mode: text", "  mode: text\n  moed: text"), "moed"),  # unknown nested key
        (lambda s: s.replace("repeats: 3", "repeats: 2"), "repeats"),  # < 3 repeats (SPEC §7.1)
        (lambda s: s.replace("slo: text", "slo: fast"), "slo"),  # unknown SLO
        (lambda s: s.replace("  mode: text", "  mode: video"), "mode"),
        (lambda s: s.replace("phase: 1", "phase: 9"), "phase"),
        (lambda s: s.replace("phase: 1", "phase: 1\nphase: 2"), "duplicate key"),
        (lambda s: s.replace("configs/backends/fake.yaml", "configs/backends/nope.yaml"), "nope.yaml"),
    ],
)
def test_invalid_experiment_rejected(tmp_path, edit, match):
    p = write_variant(tmp_path, edit)
    with pytest.raises(cfg.ConfigError, match=match):
        cfg.load_experiment(p, root=ROOT)


def test_backend_unknown_key_rejected(tmp_path):
    p = tmp_path / "b.yaml"
    p.write_text("name: fake\nhost: 127.0.0.1\nport: 8100\nprefill_ms: 10\nper_token_ms: 5\n"
                 "output_tokens: 16\nbatch: 8\n")
    with pytest.raises(cfg.ConfigError, match="batch"):
        cfg.load_backend(p)


def test_backend_unknown_name_rejected(tmp_path):
    p = tmp_path / "b.yaml"
    p.write_text("name: tgi\nhost: 127.0.0.1\nport: 8100\n")
    with pytest.raises(cfg.ConfigError):
        cfg.load_backend(p)


def test_prompt_decoding_is_fixed_by_spec(tmp_path):
    src = (ROOT / "configs" / "prompt.yaml").read_text()
    for bad in (src.replace("max_new_tokens: 256", "max_new_tokens: 128"),
                src.replace("temperature: 0.0", "temperature: 0.7")):
        p = tmp_path / "p.yaml"
        p.write_text(bad)
        with pytest.raises(cfg.ConfigError):
            cfg.load_prompt(p)


def test_model_t4_dtype_rule(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("id: x/y\nrevision: null\nrole: llm_s\ndtype: bfloat16\n")
    with pytest.raises(cfg.ConfigError, match="dtype"):
        cfg.load_model(p)


def test_resolved_dump_is_plain_data():
    e = cfg.load_experiment(EXAMPLES[0])
    d = e.resolved()
    assert d["backend"]["name"] and d["prompt"]["max_new_tokens"] == 256
    assert isinstance(d["workload"]["trace"], str)


def test_telemetry_default_rate_has_margin_above_spec_floor():
    # SPEC 8.3 needs >= 5 Hz; sampling scheduled at exactly 5 Hz measured 4.98-4.9999 Hz (P2 verifier note 5)
    from llmserve.config import TelemetryConfig

    assert TelemetryConfig().hz == 10.0
