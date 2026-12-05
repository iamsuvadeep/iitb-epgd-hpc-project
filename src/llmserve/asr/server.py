"""Whisper transcription server (P6-AC1; SPEC 4.4; ARCH 3.3 ``POST /v1/audio/transcriptions``).

Routes: ``POST /v1/audio/transcriptions`` (multipart ``file`` = a 16 kHz mono WAV) → ``{"text", "timing"}``;
``GET /health``; ``GET /stats``.

**Scheduler.** One worker coroutine takes utterances from a FIFO queue and runs them on the GPU in a single dedicated
thread (so the event loop keeps serving HTTP while the GPU works, and GPU calls never overlap):
- ``batching: none``: one utterance per Whisper call (the batch-1 server);
- ``batching: dynamic(max_batch, max_wait_ms)`` (P6-AC5): when the GPU becomes free, take every queued utterance up to
  ``max_batch``, waiting up to ``max_wait_ms`` after the first one for more; one encoder + decoder call per batch.

**Timing** returned per utterance (server side, supplementary to the client's clock, ARCH 4): ``queue_ms`` (arrival
→ batch start), ``compute_ms`` (the batch's GPU call, device synchronised before reading the clock, CLAUDE.md rule 4),
``encoder_ms`` (the encoder forward alone, CUDA events around it via forward hooks), ``batch_size``.

**Whisper call** (``WhisperEngine.transcribe``): the feature extractor pads every utterance to Whisper's fixed 30 s
window (3 000 mel frames, 128 bins for large-v3-turbo): the encoder always processes 1 500 positions whatever the
audio length (H7). Then ``generate`` with language ``en``, task ``transcribe``, greedy (``num_beams 1``, no sampling),
``max_new_tokens`` from the config.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import File, UploadFile  # module level: FastAPI resolves the (string) annotations of the routes

from llmserve.config import AsrServerConfig, ModelConfig

SAMPLE_RATE = 16_000


# --- audio --------------------------------------------------------------------------------------------------

_WAV_PCM, _WAV_FLOAT, _WAV_EXTENSIBLE = 1, 3, 0xFFFE


def read_wav_bytes(data: bytes) -> np.ndarray:
    """A 16 kHz WAV → float32 mono in [-1, 1]. Accepted encodings: 16-bit PCM, and 32-bit IEEE float, which is what
    FLEURS ships (format tag 3, with a ``fact`` chunk; stdlib ``wave`` rejects it). Also the WAVE_FORMAT_EXTENSIBLE
    wrapper around either. A small RIFF chunk walk, no new dependency. Stereo is averaged to mono; any other rate,
    encoding or sample width is rejected rather than converted or resampled silently."""
    import struct

    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE (WAV) file")
    fmt = payload = None
    pos = 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            payload = body
        pos += 8 + size + (size & 1)  # chunks are word-aligned
    if fmt is None or payload is None or len(fmt) < 16:
        raise ValueError("WAV file without a fmt or data chunk")
    tag, ch, rate, _byte_rate, _align, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == _WAV_EXTENSIBLE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]  # first two bytes of the subformat GUID
    if rate != SAMPLE_RATE:
        raise ValueError(f"audio must be {SAMPLE_RATE} Hz, got {rate}")
    if (tag, bits) == (_WAV_PCM, 16):
        x = np.frombuffer(payload, dtype="<i2", count=len(payload) // 2).astype(np.float32) / 32768.0
    elif (tag, bits) == (_WAV_FLOAT, 32):
        x = np.frombuffer(payload, dtype="<f4", count=len(payload) // 4).astype(np.float32)
    else:
        kind = {_WAV_PCM: "PCM", _WAV_FLOAT: "float"}.get(tag, f"format tag {tag}")
        raise ValueError(f"audio must be 16-bit PCM or 32-bit float, got {bits}-bit {kind}")
    return x.reshape(-1, ch).mean(axis=1).astype(np.float32) if ch > 1 else x


def write_wav_bytes(x: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """float32 [-1, 1] mono → 16-bit PCM WAV bytes (tests and synthetic audio)."""
    pcm = np.clip(np.round(np.asarray(x, dtype=np.float64) * 32767), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def audio_key(x: np.ndarray) -> str:
    """Content key of decoded audio (the fake ASR's lookup)."""
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


# --- engines ------------------------------------------------------------------------------------------------

class WhisperEngine:
    """transformers Whisper, FP16 on CUDA (SPEC 4.4). ``transcribe`` runs in the server's GPU thread."""

    def __init__(self, cfg: AsrServerConfig, model_cfg: ModelConfig) -> None:
        self.cfg, self.model_cfg = cfg, model_cfg
        self.model = self.processor = None
        self.device = cfg.device
        self._enc_events: list = []

    def load(self) -> dict:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        dtype = {"float16": torch.float16, "float32": torch.float32}.get(self.model_cfg.dtype, torch.float16)
        t0 = time.perf_counter()
        self.processor = WhisperProcessor.from_pretrained(self.model_cfg.id, revision=self.model_cfg.revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.model_cfg.id, revision=self.model_cfg.revision, torch_dtype=dtype,
            attn_implementation=self.cfg.attn_implementation).to(self.device).eval()
        self.dtype = dtype
        enc = self.model.model.encoder
        if self.device == "cuda":  # encoder time alone, from CUDA events around its forward (no extra sync)
            def pre(_m, _a):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                self._enc_events.append([ev, None])

            def post(_m, _a, _o):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                self._enc_events[-1][1] = ev

            enc.register_forward_pre_hook(pre)
            enc.register_forward_hook(post)
        load_s = time.perf_counter() - t0
        self.transcribe([np.zeros(SAMPLE_RATE, dtype=np.float32)])  # warm-up: kernels, allocator
        info = {"load_s": round(load_s, 2), "model": self.model_cfg.id, "revision": self.model_cfg.revision,
                "dtype": str(dtype), "attn_implementation": self.cfg.attn_implementation,
                "n_mels": int(self.processor.feature_extractor.feature_size),
                "window_frames": int(self.processor.feature_extractor.nb_max_frames)}
        if self.device == "cuda":
            info["weights_bytes"] = int(sum(p.numel() * p.element_size() for p in self.model.parameters()))
            info["memory_allocated_bytes"] = int(torch.cuda.memory_allocated())
        return info

    def _sync(self) -> None:
        import torch

        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def transcribe(self, audios: list[np.ndarray]) -> tuple[list[str], dict]:
        import torch

        self._enc_events.clear()
        self._sync()
        t0 = time.perf_counter()
        feats = self.processor.feature_extractor(audios, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        x = feats.input_features.to(self.device, dtype=self.dtype)
        t_feat = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(x, language="en", task="transcribe", num_beams=1, do_sample=False,
                                      max_new_tokens=self.cfg.max_new_tokens)
        self._sync()
        t1 = time.perf_counter()
        texts = [t.strip() for t in self.processor.batch_decode(out, skip_special_tokens=True)]
        enc_ms = (sum(a.elapsed_time(b) for a, b in self._enc_events if b is not None)
                  if self.device == "cuda" and self._enc_events else None)
        n_tok = int((out != self.processor.tokenizer.pad_token_id).sum()) if out.ndim == 2 else None
        return texts, {"compute_ms": 1e3 * (t1 - t0), "features_ms": 1e3 * (t_feat - t0), "encoder_ms": enc_ms,
                       "generated_tokens": n_tok, "input_shape": list(x.shape)}


class FakeAsrEngine:
    """Harness tests only: transcript looked up by audio content; time = base_ms + per_item_ms x B."""

    def __init__(self, cfg: AsrServerConfig, root: Path) -> None:
        self.cfg, self.root = cfg, root
        self.texts: dict[str, str] = {}

    def load(self) -> dict:
        import json

        with open(self.root / self.cfg.fake.manifest, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for r in rows:
            p = self.root / r["audio_path"] if r.get("audio_path") else None
            if p is not None and p.exists():
                self.texts[audio_key(read_wav_bytes(p.read_bytes()))] = r["en_text"]
        return {"fake": True, "n_known_audio": len(self.texts)}

    def transcribe(self, audios: list[np.ndarray]) -> tuple[list[str], dict]:
        t0 = time.perf_counter()
        time.sleep((self.cfg.fake.base_ms + self.cfg.fake.per_item_ms * len(audios)) / 1000.0)
        texts = [self.texts.get(audio_key(a), "") for a in audios]
        return texts, {"compute_ms": 1e3 * (time.perf_counter() - t0), "features_ms": 0.0, "encoder_ms": None,
                       "generated_tokens": None, "input_shape": [len(audios)]}


# --- scheduler ----------------------------------------------------------------------------------------------

@dataclass
class AsrJob:
    audio: np.ndarray
    t_enqueue: float = field(default_factory=time.perf_counter)
    fut: asyncio.Future | None = None


def take_batch(queue_items: list[AsrJob], batching) -> list[AsrJob]:
    """The jobs the next GPU call serves, from the queued ones in FIFO order (pure; unit-tested)."""
    if not queue_items:
        return []
    if batching.kind == "none":
        return queue_items[:1]
    return queue_items[:batching.max_batch]


class AsrScheduler:
    """FIFO queue → batches (``take_batch``) → one GPU thread. Every job gets its own timing dict."""

    def __init__(self, engine, batching, profile: dict | None = None) -> None:
        self.engine, self.batching = engine, batching
        self.profile = profile  # {"dir", "start_s", "duration_s"}: one torch.profiler window (SPEC 8.1, H7 trace)
        self.profiler = None
        self.pending: list[AsrJob] = []
        self._wake = asyncio.Event()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-gpu")
        self._task: asyncio.Task | None = None
        self.batches_run = 0
        self.requests_done = 0
        self.batch_sizes: dict[int, int] = {}
        self.max_queue = 0
        self.busy_s = 0.0
        self.active = 0

    async def start(self) -> dict:
        info = await asyncio.get_running_loop().run_in_executor(self._pool, self.engine.load)
        self._task = asyncio.create_task(self._loop())
        return info

    async def start_profile(self) -> dict:
        """P7 aligned window: open on the GPU thread (between Whisper calls, so never inside one)."""
        from llmserve.profiling.window import RemoteWindow

        def _open():
            if self.profiler is None:
                self.profiler = RemoteWindow(self.profile["dir"], name="asr", gzip_output=True,
                                             log=lambda m: print(m, flush=True))
            self.profiler.open()
            return self.profiler.info()

        return await asyncio.get_running_loop().run_in_executor(self._pool, _open)

    async def stop_profile(self) -> dict:
        def _close():
            if self.profiler is not None:
                self.profiler.close()
            return self.profiler.info() if self.profiler is not None else {}

        return await asyncio.get_running_loop().run_in_executor(self._pool, _close)

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
        if self.profiler is not None:
            await asyncio.get_running_loop().run_in_executor(self._pool, self.profiler.close)
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _call(self, audios: list[np.ndarray]):
        """The GPU thread: one Whisper call, then one profiler tick (the window opens/closes between calls)."""
        out = self.engine.transcribe(audios)
        if self.profile and self.profile.get("mode") == "remote":  # P7: the runner opens/closes the window
            if self.profiler is not None:
                self.profiler.step()
        elif self.profile:
            if self.profiler is None:
                from llmserve.profiling.window import TimedProfiler

                self.profiler = TimedProfiler(self.profile["dir"], self.profile["start_s"],
                                              self.profile["duration_s"], name="asr", arm_on_first_tick=True,
                                              gzip_output=True, log=lambda m: print(m, flush=True))
            self.profiler.tick()
        return out

    async def submit(self, audio: np.ndarray) -> tuple[str, dict]:
        job = AsrJob(audio=audio, fut=asyncio.get_running_loop().create_future())
        self.pending.append(job)
        self.max_queue = max(self.max_queue, len(self.pending))
        self._wake.set()
        return await job.fut

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            if not self.pending:
                self._wake.clear()
                await self._wake.wait()
            b = self.batching
            if b.kind == "dynamic" and b.max_wait_ms > 0 and len(self.pending) < b.max_batch:
                deadline = self.pending[0].t_enqueue + b.max_wait_ms / 1000.0
                while len(self.pending) < b.max_batch and time.perf_counter() < deadline:
                    await asyncio.sleep(min(0.001, max(0.0, deadline - time.perf_counter())))
            batch = take_batch(self.pending, b)
            del self.pending[:len(batch)]
            t_start = time.perf_counter()
            self.active = len(batch)
            try:
                texts, timing = await loop.run_in_executor(self._pool, self._call, [j.audio for j in batch])
            except Exception as e:  # report to these clients, keep serving
                for j in batch:
                    if not j.fut.done():
                        j.fut.set_exception(e)
                continue
            finally:
                self.active = 0
            self.busy_s += time.perf_counter() - t_start
            self.batches_run += 1
            self.requests_done += len(batch)
            self.batch_sizes[len(batch)] = self.batch_sizes.get(len(batch), 0) + 1
            for j, t in zip(batch, texts, strict=True):
                if not j.fut.done():
                    j.fut.set_result((t, {**timing, "queue_ms": 1e3 * (t_start - j.t_enqueue),
                                          "batch_size": len(batch)}))

    def stats(self) -> dict[str, Any]:
        return {"queue_len": len(self.pending), "active_batch_size": self.active, "batches_run": self.batches_run,
                "requests_done": self.requests_done, "max_queue": self.max_queue,
                "batch_size_hist": {str(k): v for k, v in sorted(self.batch_sizes.items())},
                "busy_s": round(self.busy_s, 3), "batching": self.batching.model_dump(),
                **({"profile_window": self.profiler.info()} if hasattr(self.profiler, "info") else {})}


def build_engine(cfg: AsrServerConfig, root: Path):
    if cfg.name == "fake_asr":
        return FakeAsrEngine(cfg, root)
    from llmserve.config import load_model

    return WhisperEngine(cfg, load_model(root / cfg.model))


def create_app(cfg: AsrServerConfig, root: Path, engine=None, profile: dict | None = None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse

    state: dict = {"ready": False}

    @asynccontextmanager
    async def lifespan(app):
        sched = AsrScheduler(engine or build_engine(cfg, root), cfg.batching, profile)
        state["sched"] = sched
        state["load"] = await sched.start()
        print(f"ASR ready: {state['load']}", flush=True)
        state["ready"] = True
        yield
        await sched.stop()

    app = FastAPI(title=f"llmserve ASR ({cfg.name})", lifespan=lifespan)

    @app.get("/health")
    async def health():
        if not state["ready"]:
            return JSONResponse({"status": "loading"}, status_code=503)
        return {"status": "ok", "model": cfg.model}

    @app.get("/stats")
    async def stats():
        return {**state["sched"].stats(), "load": state.get("load")} if state["ready"] else {}

    if profile and profile.get("mode") == "remote":  # P7: windows aligned across processes by the runner
        @app.post("/start_profile")
        async def start_profile():
            return await state["sched"].start_profile()

        @app.post("/stop_profile")
        async def stop_profile():
            return await state["sched"].stop_profile()

    @app.post("/v1/audio/transcriptions")
    async def transcribe(file: UploadFile = File(...)):  # noqa: B008 (FastAPI's dependency idiom)
        if not state["ready"]:
            raise HTTPException(503, "ASR not ready")
        try:
            audio = read_wav_bytes(await file.read())
        except Exception as e:
            raise HTTPException(400, f"bad audio: {e}") from e
        text, timing = await state["sched"].submit(audio)
        return {"text": text, "timing": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in timing.items()},
                "audio_seconds": round(len(audio) / SAMPLE_RATE, 4)}

    return app
