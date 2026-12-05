"""Result record types and validation (ARCH §3.2, §3.4, §3.5; SPEC §5.2, §7.2).

The pydantic models below are the source of truth. ``json_schemas()`` exports them as JSON Schema (draft 2020-12)
so a reader without Python can check a file. Every model forbids unknown keys: a misspelt field is an error,
never silently ignored.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

__all__ = [
    "ValidationError",
    "TraceHeader",
    "TraceRow",
    "RequestRecord",
    "Meta",
    "Summary",
    "validate_meta",
    "validate_request",
    "validate_summary",
    "validate_run_dir",
    "validate_any_run_dir",
    "json_schemas",
]

RUN_ID_PATTERN = r"^\d{8}T\d{6}-[0-9a-f]{7,40}$"  # ARCH §3.4: <UTC yyyymmddThhmmss>-<short git sha>
NonNegInt = Annotated[int, Field(ge=0)]
NonNegFloat = Annotated[float, Field(ge=0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=False)


# --- traces (ARCH §3.2) --------------------------------------------------------------------------------------

class TraceHeader(_Strict):
    trace_id: str = Field(min_length=1)
    mode: Literal["text", "speech"]
    rate_rps: float = Field(gt=0)
    n_requests: int = Field(gt=0)
    seed: int
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    created: datetime


class TraceRow(_Strict):
    i: NonNegInt
    t_offset_s: NonNegFloat
    sample_id: str = Field(min_length=1)


# --- request record (ARCH §3.5) ------------------------------------------------------------------------------

class RequestRecord(_Strict):
    i: NonNegInt
    sample_id: str = Field(min_length=1)
    t_sched_ns: int
    t_send_ns: int | None
    t_first_ns: int | None
    t_last_ns: int | None
    chunk_times_ns: list[int]
    n_out: NonNegInt | None
    # v1.2 (SPEC §5.1): from the final SSE chunk. Optional so that runs recorded before v1.2 still validate.
    finish_reason: Literal["stop", "length"] | None = None
    status: Literal["ok", "error", "timeout"]
    error: str | None
    output_text: str | None
    t_asr_ms: NonNegFloat | None
    warmup: bool
    # P6 speech mode (optional; text records never carry them): upload start (send lag is judged on it; t_send_ns is
    # the upload's end, SPEC 5.1), the gateway's first event, the ASR transcript and the ASR server's timing
    t_upload_start_ns: int | None = None
    t_asr_event_ns: int | None = None
    asr_text: str | None = None
    asr_timing: dict | None = None
    audio_seconds: NonNegFloat | None = None

    @model_validator(mode="after")
    def _consistent(self) -> RequestRecord:
        if self.status == "ok":
            missing = [k for k in ("t_send_ns", "t_last_ns", "n_out", "output_text") if getattr(self, k) is None]
            if missing:
                raise ValueError(f"status ok requires {missing}")
            if self.error is not None:
                raise ValueError("status ok must have error = null")
            # Empty-completion rule: a response with no output tokens is not a successful translation. The client
            # records it as status "error" (error "empty completion"), so it lowers the success rate instead of
            # silently counting as a success that has no TTFT.
            if self.n_out == 0:
                raise ValueError("status ok requires n_out >= 1 (record an empty completion as an error)")
            if self.t_first_ns is None or not self.chunk_times_ns:
                raise ValueError("status ok requires t_first_ns and at least one chunk time")
        elif not self.error:
            raise ValueError(f"status {self.status} requires an error message")
        times = [t for t in (self.t_send_ns, self.t_first_ns, self.t_last_ns) if t is not None]
        if times != sorted(times):
            raise ValueError("timestamps must satisfy t_send <= t_first <= t_last")
        if self.chunk_times_ns != sorted(self.chunk_times_ns):
            raise ValueError("chunk_times_ns must be non-decreasing")
        if self.chunk_times_ns and self.t_first_ns is not None and self.chunk_times_ns[0] != self.t_first_ns:
            raise ValueError("t_first_ns must equal the first chunk time")
        return self


# --- meta.json (SPEC §7.2) -----------------------------------------------------------------------------------

class ModelRef(_Strict):
    id: str = Field(min_length=1)
    revision: str | None
    role: str = Field(min_length=1)  # e.g. llm, asr, tokenizer, fake


class BackendGpu(_Strict):
    index: NonNegInt  # nvidia-smi / NVML index (= the CUDA ordinal in PCI bus order, before any pinning)
    uuid: str | None


class Hardware(_Strict):
    gpu_name: str | None
    gpu_count: NonNegInt
    driver: str | None
    cuda: str | None  # the CUDA version the *driver* supports (nvidia-smi header), e.g. 13.0 on Kaggle
    torch_cuda: str | None = None  # the CUDA runtime torch was built with (torch.version.cuda), e.g. 12.1
    cpu: str
    memory_gb: NonNegFloat
    gpu_uuids: list[str] | None = None  # v1.3 (SPEC 7.2): every visible GPU; optional for pre-v1.3 runs
    backend_gpu: BackendGpu | None = None  # v1.3: the GPU the backend used (None on the Mac / CPU)
    # P7: every GPU of the backend server(s) (TP=2, replicas) and of the ASR server, in NVML index order;
    # backend_gpu stays the first of them (optional: absent before P7)
    backend_gpus: list[BackendGpu] | None = None
    asr_gpus: list[BackendGpu] | None = None


class BackendState(_Strict):
    """How the run started from fresh backend state (SPEC §7.1 v1.1, ADR-008)."""

    method: Literal["restart", "prefix_cache_reset"]
    detail: str = Field(min_length=1)
    server_pid: int | None = None


REQUIRED_VERSIONS = ("python", "torch", "transformers", "llmserve")


class Meta(_Strict):
    schema_version: Literal[1] = 1
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    exp_id: str = Field(min_length=1)
    repeat: NonNegInt
    git_commit: str = Field(pattern=r"^[0-9a-f]{7,40}$")
    git_dirty: bool
    git_dirty_paths: list[str] | None = None  # tracked code/config paths that differed (results/ excluded)
    config_path: str
    config: dict  # full resolved config
    platform: Literal["mac", "kaggle", "other"]
    hardware: Hardware
    versions: dict[str, str]  # library -> version; must include python and torch
    # v1.5 (ARCH 6): the vLLM server's own stack (a separate venv), recorded next to the measurement stack above
    server_versions: dict[str, str] | None = None
    models: list[ModelRef] = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    seed: int
    start_utc: datetime
    end_utc: datetime
    backend_state: BackendState
    offered_rps: float | None = Field(default=None, gt=0)  # trace rate
    tokenizer: dict | None = None  # how n_out was counted (repo, commit, sha256)
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> Meta:
        for lib in REQUIRED_VERSIONS:
            if lib not in self.versions:
                raise ValueError(f"versions must include {lib!r}")
        if self.end_utc < self.start_utc:
            raise ValueError("end_utc before start_utc")
        return self


# --- summary.json (SPEC §5.2) --------------------------------------------------------------------------------

class Pctl(_Strict):
    n: NonNegInt
    mean: float | None
    p50: float | None
    p90: float | None
    p95: float | None
    p99: float | None


class Latency(_Strict):
    ttft_s: Pctl
    tpot_s: Pctl
    e2e_s: Pctl
    itl_s: Pctl


class SloResult(_Strict):
    name: Literal["text", "speech", "text_relaxed"]  # text_relaxed: v1.4 relaxed tier (SPEC 5.3)
    ttft_p95_max_s: float
    tpot_p95_max_s: float
    min_success_rate: float
    ttft_p95_s: float | None
    tpot_p95_s: float | None
    success_rate: float
    meets: bool


class SendLag(_Strict):
    n: NonNegInt
    p50: float | None
    p99: float | None
    max: float | None
    threshold_p99: float
    valid: bool


class GpuSummary(_Strict):
    """Aggregate of gpu.csv (telemetry/gpu.py summarize_csv). Fields a source cannot measure are null."""

    source: Literal["nvml", "nvidia-smi", "mac"] | None
    n_samples: NonNegInt
    achieved_hz: NonNegFloat | None = None
    window_samples: NonNegInt | None = None
    devices: list[str] = Field(default_factory=list)
    gpu_util_mean_pct: float | None = None
    mem_util_mean_pct: float | None = None
    mem_used_peak_mb: float | None = None
    power_mean_w: float | None = None
    sm_clock_mean_mhz: float | None = None
    cpu_util_mean_pct: float | None = None
    proc_rss_peak_mb: float | None = None
    mps_alloc_peak_mb: float | None = None
    mps_driver_peak_mb: float | None = None
    temp_mean_c: float | None = None  # v1.3 (SPEC 8.3 SHOULD)
    temp_peak_c: float | None = None
    throttle_share: dict[str, float] | None = None
    # P7: a run on several GPUs (TP=2, replicas, split speech) also has each GPU's own aggregate, by NVML index
    per_device: dict[str, GpuSummary] | None = None


class OutputLen(_Strict):
    """n_out over measured successful requests (SPEC §5.2, v1.2)."""

    n: NonNegInt
    mean: float | None
    p50: float | None
    p95: float | None


class CapHit(_Strict):
    """Share of measured successful requests that hit max_new_tokens (SPEC §5.2, v1.2)."""

    rate: float | None = Field(ge=0, le=1)
    n: NonNegInt
    rule: Literal["finish_reason", "n_out"]
    max_new_tokens: int = Field(ge=1)


class DriftHalf(_Strict):
    n: NonNegInt
    ttft_p95_s: float | None
    tpot_p95_s: float | None


class Drift(_Strict):
    """v1.6 (ARCH 3.2): measured requests split by send time into halves (SPEC 7.1 drift report)."""

    split: str
    first_half: DriftHalf
    second_half: DriftHalf


class TestSubset(_Strict):
    """v1.6 (SPEC 4.1): output length and cap-hit on the test samples of a load-pool trace."""

    n: NonNegInt
    note: str
    output_len: OutputLen
    cap_hit: CapHit


class Summary(_Strict):
    run_id: str
    exp_id: str
    n_requests_total: NonNegInt
    n_records: NonNegInt
    n_warmup_excluded: NonNegInt
    n_measured: NonNegInt
    n_ok: NonNegInt
    success_rate: float = Field(ge=0, le=1)
    window_s: NonNegFloat
    achieved_rps: NonNegFloat | None
    output_tokens_per_s: NonNegFloat | None
    goodput_rps: NonNegFloat | None
    latency: Latency
    output_len: OutputLen | None = None  # v1.2; optional for pre-v1.2 runs only (ARCH §3.5)
    cap_hit: CapHit | None = None  # v1.2; optional for pre-v1.2 runs only
    slo: SloResult
    # v1.4 (SPEC 5.3, ARCH 3.5): relaxed-tier verdict. Optional for pre-v1.4 runs (analyze backfills it from
    # requests.jsonl); null in speech mode and for a run early-stopped at the strict bound (strict verdict only).
    slo_relaxed: SloResult | None = None
    send_lag_ms: SendLag
    drift: Drift | None = None  # v1.6; optional for pre-v1.6 runs (ARCH 3.2)
    test_subset: TestSubset | None = None  # v1.6: only on load-pool traces
    speech: dict | None = None  # P6: per-stage latency (metrics.speech_stages), speech mode only
    early_stopped: bool = False  # aborted as saturated (SPEC §7.3); always fails the SLO
    gpu: GpuSummary | None = None  # telemetry aggregate; required when telemetry is enabled (validate_run_dir)
    backend: dict | None = None  # /stats scrape at the end of the run (our backends) or vLLM /metrics (P5)
    client: dict | None = None  # load-generator health: event-loop stalls (loadgen/client.py)

    @model_validator(mode="after")
    def _check(self) -> Summary:
        if self.n_ok > self.n_measured:
            raise ValueError("n_ok > n_measured")
        if self.n_warmup_excluded + self.n_measured != self.n_records:
            raise ValueError("n_warmup_excluded + n_measured must equal n_records")
        return self


# --- helpers -------------------------------------------------------------------------------------------------

def validate_meta(d: dict) -> Meta:
    return Meta.model_validate(d)


def validate_request(d: dict) -> RequestRecord:
    return RequestRecord.model_validate(d)


def validate_summary(d: dict) -> Summary:
    return Summary.model_validate(d)


def validate_run_dir(run_dir: str | Path) -> dict:
    """Validate meta.json, every line of requests.jsonl and summary.json. Returns counts; raises on error."""
    p = Path(run_dir)
    validate_meta(json.loads((p / "meta.json").read_text()))
    n = 0
    req = p / "requests.jsonl"
    opener = open
    if not req.exists() and (p / "requests.jsonl.gz").exists():  # ARCH 3.4: gzip if > 2 MB
        import gzip

        req, opener = p / "requests.jsonl.gz", gzip.open
    with opener(req, "rt") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    validate_request(json.loads(line))
                except ValidationError as e:
                    raise ValueError(f"requests.jsonl line {line_no}: {e}") from e
                n += 1
    meta = json.loads((p / "meta.json").read_text())
    summ = validate_summary(json.loads((p / "summary.json").read_text()))
    if summ.n_records != n:
        raise ValueError(f"summary n_records={summ.n_records} but requests.jsonl has {n}")
    if summ.run_id != meta["run_id"]:
        raise ValueError("summary run_id differs from meta run_id")
    if (meta.get("config") or {}).get("telemetry", {}).get("enabled"):
        if summ.gpu is None or not (p / "gpu.csv").exists() and not (p / "gpu.csv.gz").exists():
            raise ValueError("telemetry enabled but summary.gpu or gpu.csv is missing")
    backend_name = ((meta.get("config") or {}).get("backend") or {}).get("name")
    if backend_name in ("fake", "hf_sequential", "hf_batched") and summ.backend is None:
        raise ValueError(f"summary.backend (/stats scrape) missing for our backend {backend_name!r}")
    if backend_name == "vllm":  # P5-AC1: the server's facts (KV capacity, settings, decoding) and both stacks
        facts = (summ.backend or {}).get("server_facts")
        if not facts or not meta.get("server_versions"):
            raise ValueError("a vLLM run needs summary.backend.server_facts and meta.server_versions (P5-AC1)")
    return {"requests": n}


def json_schemas() -> dict[str, dict]:
    """JSON Schema for every file type, keyed by file name."""
    return {
        "meta.json": Meta.model_json_schema(),
        "requests.jsonl (one record per line)": RequestRecord.model_json_schema(),
        "summary.json": Summary.model_json_schema(),
        "trace header": TraceHeader.model_json_schema(),
        "trace row": TraceRow.model_json_schema(),
    }


def validate_any_run_dir(run_dir: str | Path) -> tuple[str, dict]:
    """Validate a run directory of any kind: a roofs run (``roofs.json``), an asrbench run, a batchbench run
    (``batchbench.json``), an all-reduce run (``allreduce.json``) or a load run (``requests.jsonl``). Returns (kind,
    validator result); raises on error. One dispatch for the merge tool, ``llmserve validate`` and the
    committed-results test (P4 batch A: batchbench runs have no requests.jsonl)."""
    p = Path(run_dir)
    if (p / "roofs.json").exists():
        from llmserve.profiling import roofs

        return "roofs", roofs.validate_roofs_dir(p)
    if (p / "asrbench.json").exists():  # P6 offline Whisper lever
        from llmserve.profiling import asrbench

        return "asrbench", asrbench.validate_asrbench_dir(p)
    if (p / "batchbench.json").exists():
        from llmserve.profiling import batchbench

        return "batchbench", batchbench.validate_batchbench_dir(p)
    if (p / "allreduce.json").exists():  # P7-AC1 NCCL microbenchmark
        from llmserve.profiling import allreduce

        return "allreduce", allreduce.validate_allreduce_dir(p)
    return "load", validate_run_dir(p)
