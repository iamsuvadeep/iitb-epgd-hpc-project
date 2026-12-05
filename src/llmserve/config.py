"""Load and validate YAML configs (experiment, backend, model, prompt).

Design (see docs/notes/P1-foundations.md):
- Every model forbids unknown keys, and the YAML loader rejects duplicate keys, so a typo can never silently
  fall back to a default.
- An experiment references its backend, model and prompt configs by repo-relative path. ``load_experiment``
  loads and validates all of them, and ``Experiment.resolved()`` gives the full resolved config for meta.json.
- Values the SPEC fixes (greedy decoding, max_new_tokens = 256, >= 3 repeats, FP16-compatible dtypes) are encoded
  as types, so a config that contradicts the SPEC fails to load.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator


class ConfigError(ValueError):
    """A config file is missing, malformed or violates the schema."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- YAML loading --------------------------------------------------------------------------------------------

class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ConfigError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def read_yaml(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    try:
        data = yaml.load(p.read_text(), Loader=_UniqueKeyLoader)  # noqa: S506 (safe loader subclass)
    except yaml.YAMLError as e:
        raise ConfigError(f"{p}: invalid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{p}: top level must be a mapping")
    return data


def _validate(model, data: dict, path: Path):
    try:
        if isinstance(model, TypeAdapter):
            return model.validate_python(data)
        return model.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{path}: {e}") from e


def find_root(start: str | Path) -> Path:
    """Repo root = nearest ancestor containing pyproject.toml."""
    p = Path(start).resolve()
    for d in [p, *p.parents]:
        if (d / "pyproject.toml").is_file():
            return d
    raise ConfigError(f"no pyproject.toml above {start}")


# --- model ---------------------------------------------------------------------------------------------------

class ModelConfig(_Strict):
    id: str = Field(min_length=1)  # Hugging Face repo id
    revision: str | None  # commit sha; null = resolve at download time and record in meta.json
    role: Literal["llm_s", "llm_s_int4", "llm_l", "llm_l_int4", "asr", "dev", "fake"]
    dtype: Literal["float16", "float32", "auto"]  # no bfloat16: the T4 (sm75) has no bf16 (SPEC §4.4)
    tokenizer: str | None = None  # defaults to id; "builtin:whitespace" = count words (fake backend only)
    # revision of the tokenizer repo when it is not ``id`` (P5: the INT4 checkpoint's model config names the official
    # Llama repo as tokenizer so that every configuration counts n_out and renders the prompt identically)
    tokenizer_revision: str | None = None
    tokenizer_mirror: str | None = None  # ungated copy used ONLY for offline token counting
    chat_template_kwargs: dict[str, str] = Field(default_factory=dict)
    notes: str = ""


# --- prompt (SPEC §4.3) --------------------------------------------------------------------------------------

class FewShotPair(_Strict):
    fleurs_id: int
    sample_id: str
    en: str = Field(min_length=1)
    hi: str = Field(min_length=1)


class PromptConfig(_Strict):
    system_prompt: str = Field(min_length=1)
    few_shot_split: Literal["dev"] = "dev"
    few_shot: list[FewShotPair] = Field(min_length=2, max_length=2)
    max_new_tokens: Literal[256] = 256
    temperature: Literal[0.0] = 0.0  # greedy decoding


# --- backends (ARCH §3.3) ------------------------------------------------------------------------------------

class _BackendBase(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(ge=1024, le=65535)
    # P7 (placement, SPEC 6.2 O4): pin this server process to these physical GPUs (CUDA_VISIBLE_DEVICES, PCI bus
    # order = NVML index); inside the process they are cuda:0..n-1, so a pinned torch backend says device "cuda".
    # None = no pinning (every GPU visible; the backend's device picks one, cuda = cuda:0).
    gpus: list[int] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _pinned(self):
        if self.gpus is not None:
            if len(set(self.gpus)) != len(self.gpus) or min(self.gpus) < 0:
                raise ValueError(f"gpus must be distinct GPU indices >= 0, got {self.gpus}")
            dev = getattr(self, "device", "cuda")
            if dev != "cuda":
                raise ValueError(f"a pinned backend (gpus {self.gpus}) uses device 'cuda' (its first visible GPU), "
                                 f"not {dev!r}")
        return self


class FakeBackendConfig(_BackendBase):
    """Deterministic fake model (P2): service time = prefill_ms + (k - 1) * per_token_ms for k output tokens.

    ``length_mode: fixed`` → k = output_tokens. ``length_mode: hash`` (P3-AC7c) → k is a deterministic function of the
    request's last user message, uniform-ish in [output_tokens_min, output_tokens]: variable service times that are
    identical every time the same sample is sent, as with a greedy model.
    """

    name: Literal["fake"]
    prefill_ms: float = Field(ge=0)
    per_token_ms: float = Field(ge=0)
    output_tokens: int = Field(ge=1)
    length_mode: Literal["fixed", "hash"] = "fixed"
    output_tokens_min: int | None = Field(default=None, ge=1)
    # P6-AC0(b): ``stepped`` = a vLLM-like continuous batcher (never a model result): each request's first token
    # comes prefill_ms after it arrives (its own timer); then one global engine step every
    # per_token_ms + step_ms_per_seq x (active streams) gives one token to every active stream at once.
    engine: Literal["sequential", "stepped"] = "sequential"
    step_ms_per_seq: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _engine(self) -> FakeBackendConfig:
        if self.engine == "sequential" and self.step_ms_per_seq:
            raise ValueError("step_ms_per_seq applies to engine stepped only")
        return self

    @model_validator(mode="after")
    def _lengths(self) -> FakeBackendConfig:
        if self.length_mode == "hash":
            if self.output_tokens_min is None or self.output_tokens_min > self.output_tokens:
                raise ValueError("length_mode hash needs 1 <= output_tokens_min <= output_tokens")
        elif self.output_tokens_min is not None:
            raise ValueError("output_tokens_min applies to length_mode hash only")
        return self


class HfSequentialBackendConfig(_BackendBase):
    """Baseline (P2/P3): transformers generate, one request at a time."""

    name: Literal["hf_sequential"]
    model: str  # path to configs/models/*.yaml
    device: Literal["mps", "cuda", "cpu"]
    # transformers attention kernel. "sdpa" = torch scaled_dot_product_attention (default; on the T4 its
    # memory-efficient kernel, FlashAttention-2 needs sm80). "eager" = plain matmul + softmax: needed on macOS 13.2,
    # where the MPS SDPA path crashes inside MPSGraph ("mps_matmul: incompatible dimensions").
    attn_implementation: Literal["sdpa", "eager"] = "sdpa"


class BatchPolicyStatic(_Strict):
    """static(B, timeout) (P4, SPEC 6.2 O1): arrival-side batches of B requests, closed early by the timeout."""

    kind: Literal["static"]
    batch_size: int = Field(ge=1, le=256)
    timeout_ms: float = Field(ge=0)


class BatchPolicyDynamic(_Strict):
    """dynamic(max_batch, max_wait_ms) (P4, SPEC 6.2 O1): batch formed when the GPU is free, up to max_batch."""

    kind: Literal["dynamic"]
    max_batch: int = Field(ge=1, le=256)
    max_wait_ms: float = Field(default=0.0, ge=0)


BatchPolicy = Annotated[BatchPolicyStatic | BatchPolicyDynamic, Field(discriminator="kind")]


class FakeBatchTiming(_Strict):
    """Timing of the fake batch model (harness and scheduler tests, never a model result). For a batch of B rows:
    first token of every row at prefill_ms + prefill_ms_per_seq * B; then one token per row every
    step_ms + step_ms_per_seq * B. Output lengths as in the fake sequential backend (fixed or per-sample hash)."""

    prefill_ms: float = Field(ge=0)
    prefill_ms_per_seq: float = Field(default=0.0, ge=0)
    step_ms: float = Field(ge=0)
    step_ms_per_seq: float = Field(default=0.0, ge=0)
    output_tokens: int = Field(ge=1)
    length_mode: Literal["fixed", "hash"] = "fixed"
    output_tokens_min: int | None = Field(default=None, ge=1)


class HfBatchedBackendConfig(_BackendBase):
    """O1 (P4): our own request-level batching on transformers (static or dynamic policy), per-sequence streaming.
    With a fake model config (role fake) the decode loop is replaced by ``fake`` timing (tests only)."""

    name: Literal["hf_batched"]
    model: str  # path to configs/models/*.yaml
    device: Literal["mps", "cuda", "cpu"]
    attn_implementation: Literal["sdpa", "eager"] = "sdpa"
    policy: BatchPolicy
    fake: FakeBatchTiming | None = None


class VllmBackendConfig(_BackendBase):
    """O2/O3 (P5): vLLM's own OpenAI server, launched from its separate venv (ARCH 6 v1.5, ADR-012). No vLLM code of
    ours: ``vllm_launcher`` builds the command line. SPEC 6.2 "Fair vLLM settings" are enforced here: CUDA graphs on
    (eager only as a labelled ablation); decoding is pure greedy with repetition_penalty 1.0 whatever the checkpoint's
    generation_config says (the launcher always passes the override; it is not configurable)."""

    name: Literal["vllm"]
    model: str  # configs/models/*.yaml: weights id + revision, tokenizer (+ revision), chat-template pin
    device: Literal["cuda"] = "cuda"
    python: str = ".venv-vllm/bin/python"  # the vLLM venv's interpreter, relative to the repo root
    quantization: Literal["awq", "gptq"] | None = None  # None = FP16 (SPEC 4.4: no bf16 on the T4)
    max_model_len: int = Field(default=2048, ge=512)
    max_num_seqs: int = Field(default=256, ge=1)
    gpu_memory_utilization: float = Field(default=0.90, gt=0.1, le=0.98)
    enable_prefix_caching: bool = False  # the H4 ablation switch
    # None = vLLM's default (V0 engine: off unless max_model_len > 32k); recorded from the server log either way
    enable_chunked_prefill: bool | None = None
    max_num_batched_tokens: int | None = Field(default=None, ge=1)
    enforce_eager: bool = False  # SPEC 6.2: only as a labelled ablation (eager_ablation names it)
    eager_ablation: str | None = None
    seed: int = 0
    # P7 O4(a): tensor parallelism across the session's 2 T4s (vLLM's own workers + NCCL all-reduce)
    tensor_parallel_size: int = Field(default=1, ge=1, le=2)

    @model_validator(mode="after")
    def _tp(self) -> VllmBackendConfig:
        if self.gpus is not None and len(self.gpus) != self.tensor_parallel_size:
            raise ValueError(f"gpus {self.gpus} must list exactly tensor_parallel_size = "
                             f"{self.tensor_parallel_size} GPUs")
        return self

    @model_validator(mode="after")
    def _fair(self) -> VllmBackendConfig:
        if self.enforce_eager != (self.eager_ablation is not None):
            raise ValueError("enforce_eager is allowed only as a labelled ablation: set it together with "
                             "eager_ablation: <label> (SPEC 6.2 v1.5), and never one without the other")
        return self


BackendConfig = Annotated[FakeBackendConfig | HfSequentialBackendConfig | HfBatchedBackendConfig | VllmBackendConfig,
                          Field(discriminator="name")]
_BACKEND = TypeAdapter(BackendConfig)


# --- ASR server (P6, SPEC 4.4 / ARCH 3.3 /v1/audio/transcriptions) ---------------------------------------------

class AsrBatchNone(_Strict):
    """One utterance per Whisper call, first come first served (the batch-1 server)."""

    kind: Literal["none"]


class AsrBatchDynamic(_Strict):
    """P6-AC5 ASR-side improvement: when the GPU is free, take every queued utterance (up to max_batch), waiting up to
    max_wait_ms after the first for more; one Whisper encoder + decoder call per batch."""

    kind: Literal["dynamic"]
    max_batch: int = Field(ge=1, le=64)
    max_wait_ms: float = Field(default=0.0, ge=0)


AsrBatching = Annotated[AsrBatchNone | AsrBatchDynamic, Field(discriminator="kind")]


class FakeAsrTiming(_Strict):
    """Fake ASR (tests only, never a result): the transcript is the manifest's ``en_text`` of the audio file with the
    same PCM content; a batch of B utterances takes base_ms + per_item_ms x B (a sleep in the worker thread)."""

    manifest: str = "data/manifests/fleurs_en_hi_test.jsonl"
    base_ms: float = Field(ge=0)
    per_item_ms: float = Field(default=0.0, ge=0)


class AsrServerConfig(_BackendBase):
    """Whisper transcription server (P6-AC1; ARCH 3.3). ``whisper``: transformers WhisperForConditionalGeneration,
    FP16 on the T4 (SPEC 4.4: language en, task transcribe, greedy). ``fake_asr``: harness tests."""

    name: Literal["whisper", "fake_asr"]
    model: str | None = None  # configs/models/*.yaml (role asr or dev); required for whisper
    device: Literal["cuda", "mps", "cpu"] = "cuda"
    attn_implementation: Literal["sdpa", "eager"] = "sdpa"
    batching: AsrBatching = AsrBatchNone(kind="none")
    max_new_tokens: int = Field(default=128, ge=1, le=440)  # FLEURS sentences are < 80 tokens; 448 is Whisper's max
    fake: FakeAsrTiming | None = None

    @model_validator(mode="after")
    def _kind(self) -> AsrServerConfig:
        if self.name == "whisper" and (self.model is None or self.fake is not None):
            raise ValueError("whisper needs `model` and no `fake` block")
        if self.name == "fake_asr" and self.fake is None:
            raise ValueError("fake_asr needs a `fake` timing block")
        return self


def load_asr(path: str | Path) -> AsrServerConfig:
    p = Path(path)
    return _validate(AsrServerConfig, read_yaml(p), p)


class SpeechConfig(_Strict):
    """Speech mode (P6): the gateway (ARCH 1, 3.3) in front of the ASR server and the LLM backend."""

    asr: str  # configs/backends/asr_*.yaml
    gateway_host: str = "127.0.0.1"
    gateway_port: int = Field(ge=1024, le=65535)


# --- trace replay (SPEC §7.5, v1.2) -----------------------------------------------------------------------------

class ReplaySearch(_Strict):
    n_requests: int = Field(ge=1)  # the trace the real protocol would use (same generator, seed, n, warm-up rule)
    seed: int
    start_rps: float = Field(gt=0)
    rel_tol: float = Field(default=0.02, gt=0, le=0.02)  # SPEC 7.5: search lambda to +-2 %


class ReplaySpread(_Strict):
    n_seeds: int = Field(default=20, ge=20)  # SPEC 7.5: spread of P95 TTFT at capacity over 20 trace seeds
    first_seed: int = 1


class ReplayValidation(_Strict):
    a_exp: str  # (a) the real low-load runs (P3-AC3a), replayed on their own trace
    # (b) one real run (>= 100 measured) at the replay capacity. With ``tiers`` (v1.4) each tier names its own (b).
    b_exp: str | None = None
    b_n_requests: int | None = Field(default=None, ge=1)
    b_seed: int | None = None


class ReplayTierB(_Strict):
    """v1.4 (SPEC 7.5 Tiers): the (b) validation run of one SLO tier, at that tier's replay capacity."""

    b_exp: str
    b_n_requests: int = Field(ge=1)
    b_seed: int


class ReplayFixedCalibration(_Strict):
    """v1.7 (P7-AC0a, ADR-014): replay new service-time runs with the step-2a factors of an EARLIER replay (P3's,
    as carried by P4's file), with no new validation run. The source's per-tier (b)-factor and (iv) inputs are
    replayed too, as a labelled sensitivity."""

    source_replay_exp: str  # results/<exp>/replay.json
    tiers: list[Literal["strict", "relaxed"]] = Field(min_length=1)


class ReplayFile(_Strict):
    exp_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    phase: int = Field(ge=1, le=8)
    description: str = ""
    service_time_exp: str  # results/<exp>/: the back_to_back service-time runs (SPEC 7.5 step 1)
    slo: Literal["text"]  # SPEC 7.5 scope: text mode only
    split: Literal["test"] = "test"
    search: ReplaySearch
    spread: ReplaySpread = ReplaySpread()
    validation: ReplayValidation | None = None
    # v1.4 (SPEC 7.5 Tiers, ARCH 3.6): capacity at both SLO tiers, same calibration, each tier with its own (b).
    # Without it the file is the v1.3 strict-only replay (P3).
    tiers: dict[Literal["strict", "relaxed"], ReplayTierB] | None = None
    fixed_calibration: ReplayFixedCalibration | None = None

    @model_validator(mode="after")
    def _b(self) -> ReplayFile:
        if self.fixed_calibration is not None:
            if self.validation is not None or self.tiers is not None:
                raise ValueError("fixed_calibration (P7-AC0a) takes no validation runs: no validation, no tiers")
            return self
        if self.validation is None:
            raise ValueError("validation is required (unless fixed_calibration is given)")
        v = self.validation
        b = (v.b_exp, v.b_n_requests, v.b_seed)
        if self.tiers is None and None in b:
            raise ValueError("validation needs b_exp, b_n_requests and b_seed (or give per-tier ones under tiers)")
        if self.tiers is not None:
            if any(x is not None for x in b):
                raise ValueError("with tiers, each tier names its own (b) run: no validation.b_* fields")
            if "strict" not in self.tiers:
                raise ValueError("tiers must include strict (the headline tier, SPEC 5.3)")
        return self


def load_replay(path: str | Path) -> ReplayFile:
    p = Path(path)
    return _validate(ReplayFile, read_yaml(p), p)


# --- experiment ----------------------------------------------------------------------------------------------

class WorkloadConfig(_Strict):
    mode: Literal["text", "speech"]
    split: Literal["test"] = "test"  # dev supplies few-shot examples only (SPEC §4.1)
    trace: str  # results/traces/<trace_id>.jsonl


class LoadgenConfig(_Strict):
    # "open_loop" (ARCH §4, every load test) or "back_to_back" (v1.2, SPEC §7.5 step 1: service-time runs only; each
    # request is sent after the previous response has fully arrived, so nothing ever queues; never a load-test point).
    mode: Literal["open_loop", "back_to_back"] = "open_loop"
    # back_to_back only (SPEC §7.5): warm-up = the first ``warmup_n`` samples of a seeded permutation of the dev split,
    # few-shot IDs excluded; then every trace row is measured (the 10 % warm-up rule does not apply).
    warmup_split: Literal["dev"] | None = None
    warmup_n: int | None = Field(default=None, ge=1)
    warmup_seed: int | None = None
    request_timeout_s: float = Field(default=300.0, gt=0)
    # P5: number of client processes sharing the trace (loadgen/client.py run_sharded). 1 = the single-process client of
    # P2-P4. Open-loop only: back_to_back never has more than one request in flight.
    workers: int = Field(default=1, ge=1, le=8)
    # P6-AC0(b): the HTTP client. aiohttp (P5 on, loadgen/client.py) or httpx = the P2-P4 client restored verbatim
    # (loadgen/client_httpx.py, single process only), for the client A/B check only.
    client: Literal["aiohttp", "httpx"] = "aiohttp"
    # Abort a saturated run once enough measured requests have waited this long for a first token that their P95 TTFT
    # provably exceeds it (loadgen/client.py early_stop_count; SPEC 7.3:
    # such runs fail anyway). None = never. Sweeps set it from sweep.early_stop_ttft_factor.
    early_stop_ttft_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _mode_fields(self) -> LoadgenConfig:
        b2b = (self.warmup_split, self.warmup_n, self.warmup_seed)
        if self.mode == "back_to_back":
            if None in b2b:
                raise ValueError("loadgen.mode back_to_back needs warmup_split, warmup_n and warmup_seed (SPEC 7.5)")
            if self.early_stop_ttft_s is not None:
                raise ValueError("early stop is for saturated open-loop runs; back_to_back never queues")
            if self.workers != 1:
                raise ValueError("back_to_back sends one request at a time: workers must be 1")
        elif any(v is not None for v in b2b):
            raise ValueError("warmup_split/warmup_n/warmup_seed apply to loadgen.mode back_to_back only")
        if self.client == "httpx" and self.mode != "open_loop":
            raise ValueError("loadgen.client applies to open-loop runs only (back_to_back always uses aiohttp)")
        if self.client == "httpx" and self.workers != 1:
            raise ValueError("the httpx client (P2-P4) is single-process: workers must be 1")
        return self


class TelemetryConfig(_Strict):
    enabled: bool = True
    # SPEC §8.3: >= 5 Hz. The default is 10: a sampler scheduled at exactly 5 Hz achieves 4.98-4.9999 Hz over a run
    # ((n - 1) intervals / span), just under the floor (P2 verifier note 5).
    hz: float = Field(default=10.0, ge=5.0)


class ProfileConfig(_Strict):
    """One torch.profiler window per run (SPEC 8.1). Either a timed window (``start_s`` after the load starts,
    ``duration_s`` long), or (P7) ``bracket_load``: the window opens before the first request and closes after the
    last response, so a vLLM engine is idle when its profiler toggles (vLLM 0.7.3 with tensor_parallel_size 2
    deadlocked when the window opened mid-step, p7b). Use bracket_load with a short trace: the whole load is traced."""

    start_s: float | None = Field(default=None, ge=0)
    duration_s: float | None = Field(default=None, gt=0, le=30)  # short windows keep traces bounded (SPEC §8.1)
    bracket_load: bool = False

    @model_validator(mode="after")
    def _mode(self) -> ProfileConfig:
        given = (self.start_s is not None, self.duration_s is not None)
        if given != ((False, False) if self.bracket_load else (True, True)):
            raise ValueError("profile: give start_s and duration_s (timed window), or bracket_load: true, not both")
        return self


class SweepConfig(_Strict):
    """Capacity search (SPEC §7.3), used from P2."""

    start_rps: float = Field(gt=0)
    # trace length per probe: a fixed n (P2-P5), or (v1.6, SPEC 7.1 ADR-013) the steady-state window: n_measured >=
    # max(min_measured, ceil(window_s x rate)), so every probe's measured sends span ~window_s; n > 265 draws from
    # the text load pool (SPEC 4.1). Exactly one of n_requests / window_s.
    n_requests: int | None = Field(default=None, ge=50)
    window_s: float | None = Field(default=None, ge=60)
    min_measured: int = Field(default=200, ge=200)
    seed: int
    max_bisect_steps: int = Field(default=3, ge=0, le=3)
    rel_tol: float = Field(default=0.10, gt=0, le=0.10)
    early_stop_ttft_factor: float = Field(default=5.0, ge=1)
    # v1.4 (SPEC 7.3 Tiers): which SLO tier the search judges. A relaxed sweep stops saturated runs at 5 x 5.0 s.
    tier: Literal["strict", "relaxed"] = "strict"
    # v1.6 P6-AC0(c): re-check a known bracket [lo, hi] (3 runs each) and continue the search if it moved
    bracket_rps: tuple[float, float] | None = None
    # judge the same runs for the relaxed tier too (SPEC 7.3 v1.4: a completed run counts for both tiers): after the
    # strict search, a relaxed search starting from the strict bracket reuses every run and adds runs only where the
    # relaxed verdict needs them; written to sweep-relaxed.json next to sweep.json
    also_relaxed: bool = False
    # largest rate to probe (P6 speech: a 60 s window with n <= 265 exists only up to ~3.97 req/s, SPEC 4.1/7.1);
    # the runner also applies that limit automatically to speech sweeps with window_s
    max_rps: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _length(self) -> SweepConfig:
        if (self.n_requests is None) == (self.window_s is None):
            raise ValueError("sweep needs exactly one of n_requests (fixed trace length) or window_s (SPEC 7.1 v1.6)")
        if self.also_relaxed and self.tier != "strict":
            raise ValueError("also_relaxed extends a strict sweep")
        if self.bracket_rps is not None and not self.bracket_rps[0] < self.bracket_rps[1]:
            raise ValueError("bracket_rps needs lo < hi")
        return self

    def trace_length(self, rate_rps: float) -> int:
        if self.n_requests is not None:
            return self.n_requests
        from llmserve.workload.traces import window_trace_length

        return window_trace_length(rate_rps, self.window_s, self.min_measured)


class ReplicasConfig(_Strict):
    """P7 O4(c) (SPEC 6.2): ``count`` copies of the backend, each pinned to its own GPU(s), behind our load balancer
    (``gateway/app.py``). The client talks to the balancer only; the backend config is shared, only the pin and port
    differ. One replica behind the balancer is allowed too, so a 1-GPU reference and the 2-replica configuration
    differ in the replica count alone (P7-AC4)."""

    gpus: list[list[int]] = Field(min_length=1)  # one pin per replica
    ports: list[int] | None = None  # default: the backend's port + k
    policy: Literal["least_outstanding", "round_robin"] = "least_outstanding"
    balancer_host: str = "127.0.0.1"
    balancer_port: int = Field(ge=1024, le=65535)

    @property
    def count(self) -> int:
        return len(self.gpus)

    @model_validator(mode="after")
    def _distinct(self) -> ReplicasConfig:
        flat = [g for pin in self.gpus for g in pin]
        if any(not pin for pin in self.gpus) or len(set(flat)) != len(flat):
            raise ValueError(f"replicas.gpus {self.gpus}: every replica needs its own, non-empty set of GPUs")
        if self.ports is not None and (len(self.ports) != self.count or len(set(self.ports)) != self.count):
            raise ValueError("replicas.ports: one distinct port per replica")
        return self

    def port_of(self, k: int, backend_port: int) -> int:
        return self.ports[k] if self.ports else backend_port + k


class ExperimentFile(_Strict):
    exp_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    phase: int = Field(ge=1, le=8)
    description: str = ""
    series: str | None = None  # figure series label: experiments at different rates that form one curve
    backend: str  # path to configs/backends/*.yaml
    model: str  # path to configs/models/*.yaml (tokenizer for n_out counting, prompt template)
    prompt: str = "configs/prompt.yaml"
    workload: WorkloadConfig
    slo: Literal["text", "speech"]
    repeats: int = Field(default=3, ge=1)  # SPEC §7.1: >= 3, except a replay validation (b) run (below)
    # SPEC §7.5 step 3 (b): "one real run (>= 100 measured requests) at the replay capacity". Only such an experiment
    # may have fewer than 3 repeats; it is evidence for the replay, never a reported point of its own.
    replay_validation: bool = False
    loadgen: LoadgenConfig = LoadgenConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    profile: ProfileConfig | None = None
    sweep: SweepConfig | None = None
    # v1.4 (SPEC 7.3 "Censored strict result"), request-level batchers only: 3 repeats on the P3 low-load trace
    # text-r0.05-n70-s1; `llmserve sweep` runs them and writes sweep.json with the censored strict result.
    censored_strict: bool = False
    speech: SpeechConfig | None = None  # P6: required exactly when workload.mode is speech
    replicas: ReplicasConfig | None = None  # P7 O4(c): backend replicas behind our load balancer
    # P7-AC5 COULD: the run needs a running CUDA MPS control daemon (platforms/kaggle/mps.sh start), so ASR and LLM
    # share GPU 0 spatially; the runner refuses to start without one, so a run can never be mislabelled
    mps: bool = False

    @model_validator(mode="after")
    def _bracket(self) -> ExperimentFile:
        if self.profile is not None and self.profile.bracket_load and (
                self.workload.mode != "text" or self.replicas is not None or self.sweep is not None):
            raise ValueError("profile.bracket_load is for a single text-mode vLLM run (no speech, replicas, sweep)")
        return self

    @model_validator(mode="after")
    def _replicas(self) -> ExperimentFile:
        if self.replicas is not None and (self.workload.mode != "text" or self.profile is not None):
            raise ValueError("replicas (O4c) are a text-mode configuration without a profiler window")
        return self

    @model_validator(mode="after")
    def _speech(self) -> ExperimentFile:
        sp = self.workload.mode == "speech"
        if sp != (self.speech is not None):
            raise ValueError("a speech-mode workload needs a `speech:` block (ASR + gateway), and only it")
        if sp != (self.slo == "speech"):
            raise ValueError("speech mode is judged at the speech SLO (SPEC 5.3), and only speech mode")
        return self

    @model_validator(mode="after")
    def _tiers(self) -> ExperimentFile:
        if self.sweep is not None and self.sweep.also_relaxed and self.slo != "text":
            raise ValueError("the relaxed tier exists for the text SLO only (SPEC 5.3)")
        if self.sweep is not None and self.sweep.tier == "relaxed" and self.slo != "text":
            raise ValueError("the relaxed tier exists for the text SLO only (SPEC 5.3)")
        if self.censored_strict:
            if self.sweep is not None or self.loadgen.mode != "open_loop" or self.replay_validation:
                raise ValueError("censored_strict is its own open-loop experiment: no sweep, no replay validation")
            if self.slo != "text" or self.workload.mode != "text":
                raise ValueError("the censored strict test is a text-mode test (SPEC 7.3 v1.4)")
            if not Path(self.workload.trace).name.startswith("text-r0.05-n70-s1-"):
                raise ValueError("the censored strict test runs on the P3 low-load trace text-r0.05-n70-s1 "
                                 "(SPEC 7.3 v1.4)")
        return self

    @model_validator(mode="after")
    def _repeats(self) -> ExperimentFile:
        if self.repeats < 3 and not self.replay_validation:
            raise ValueError("repeats must be >= 3 (SPEC 7.1); only a replay validation (b) run may have 1")
        if self.replay_validation and (self.loadgen.mode != "open_loop" or self.sweep is not None):
            raise ValueError("a replay validation run is a single real open-loop run (SPEC 7.5 step 3)")
        return self

    @model_validator(mode="after")
    def _b2b_is_not_a_load_test(self) -> ExperimentFile:
        if self.loadgen.mode == "back_to_back" and self.sweep is not None:
            raise ValueError("a back_to_back experiment is never a load test: no sweep section (ARCH 4)")
        return self


@dataclass(frozen=True)
class Experiment:
    path: Path
    root: Path
    file: ExperimentFile
    backend: FakeBackendConfig | HfSequentialBackendConfig | HfBatchedBackendConfig | VllmBackendConfig
    model: ModelConfig
    prompt: PromptConfig
    asr: AsrServerConfig | None = None  # speech mode (P6)
    asr_model: ModelConfig | None = None

    def __getattr__(self, name):  # exp.exp_id, exp.workload, ... delegate to the file model
        return getattr(self.file, name)

    def resolved(self) -> dict:
        """Full resolved config (plain JSON-able data) for meta.json."""
        d = self.file.model_dump(mode="json")
        d["config_path"] = str(self.path.relative_to(self.root)) if self.path.is_relative_to(self.root) else str(
            self.path)
        d["backend"] = self.backend.model_dump(mode="json")
        d["backend_path"] = self.file.backend
        d["model"] = self.model.model_dump(mode="json")
        d["model_path"] = self.file.model
        d["prompt"] = self.prompt.model_dump(mode="json")
        d["prompt_path"] = self.file.prompt
        if self.asr is not None:
            d["speech"]["asr_config"] = self.asr.model_dump(mode="json")
            d["speech"]["asr_model"] = self.asr_model.model_dump(mode="json") if self.asr_model else None
        return d


# --- loaders -------------------------------------------------------------------------------------------------

def load_model(path: str | Path) -> ModelConfig:
    p = Path(path)
    return _validate(ModelConfig, read_yaml(p), p)


def load_prompt(path: str | Path) -> PromptConfig:
    p = Path(path)
    return _validate(PromptConfig, read_yaml(p), p)


def load_backend(path: str | Path):
    p = Path(path)
    return _validate(_BACKEND, read_yaml(p), p)


def load_experiment(path: str | Path, root: str | Path | None = None) -> Experiment:
    p = Path(path).resolve()
    r = Path(root).resolve() if root else find_root(p)
    f = _validate(ExperimentFile, read_yaml(p), p)
    backend = load_backend(r / f.backend)
    if isinstance(backend, VllmBackendConfig):
        # vLLM answers only to its served model name, which is the weights' repo id: the client sends the experiment
        # model's id, so the two must agree (the INT4 experiment's model config is the INT4 checkpoint's)
        bm = load_model(r / backend.model)
        em = load_model(r / f.model)
        if bm.id != em.id:
            raise ConfigError(f"{r / f.backend}: the vLLM model {bm.id!r} differs from the experiment's model "
                              f"{em.id!r} (requests carry the experiment model's id)")
    if isinstance(backend, HfSequentialBackendConfig | HfBatchedBackendConfig):
        bm = load_model(r / backend.model)
        if isinstance(backend, HfBatchedBackendConfig) and (bm.role == "fake") != (backend.fake is not None):
            raise ConfigError(f"{r / f.backend}: hf_batched needs `fake` timing exactly when its model is the fake "
                              "model")
    asr = asr_model = None
    if f.speech is not None:
        asr = load_asr(r / f.speech.asr)
        asr_model = load_model(r / asr.model) if asr.model else None
        if asr_model is not None and asr_model.role not in ("asr", "dev"):
            raise ConfigError(f"{r / f.speech.asr}: the ASR model config must have role asr (or dev on the M1)")
    return Experiment(path=p, root=r, file=f, backend=backend, model=load_model(r / f.model),
                      prompt=load_prompt(r / f.prompt), asr=asr, asr_model=asr_model)
