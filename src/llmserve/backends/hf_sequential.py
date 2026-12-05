"""Baseline backend (SPEC §6.1): Hugging Face ``generate``, FP16, KV cache on, one request at a time (FIFO).

Honest baseline: the library's default KV cache, no FP32, no artificial delay. It is "sequential" only in serving
policy: requests wait in a FIFO queue (``FifoEngine``) and each one runs alone, at batch size 1.

Details that matter for measurement:
- **Decoding = pure greedy** (SPEC §4.3): ``do_sample=False``, ``max_new_tokens`` from the request, stop at EOS.
  We also force ``repetition_penalty=1.0``, ``temperature/top_p/top_k=None``: some checkpoints ship sampling or
  penalty defaults in ``generation_config.json`` (Qwen2.5: ``repetition_penalty=1.05``; Llama-3.2: ``temperature 0.6,
  top_p 0.9``), which would make "greedy" differ between backends. vLLM must be configured the same way (P5).
- **Per-token streaming.** transformers' ``TextIteratorStreamer`` holds text back until a space; for Hindi that means
  one chunk per *word*, which would delay TTFT and coarsen ITL. ``DeltaStreamer`` emits after every token instead:
  it decodes the whole generated sequence and sends the new suffix, holding back only an incomplete UTF-8 character
  (decoded as U+FFFD). That matches vLLM's incremental detokeniser, so TTFT/ITL mean the same thing on both.
- **One torch thread.** All model work (load, warm-up, generate) runs on one dedicated worker thread, so the asyncio
  event loop keeps serving ``/health`` and ``/stats`` and receiving new requests while a request generates.
- **macOS 13.2 workarounds** (``patch_for_old_macos``, applied only on macOS < 14 with device mps). MPS there lacks
  two integer ops that ``generate`` uses on token ids and positions:
  ``torch.isin`` on int64 (EOS/pad checks) → replaced by exact broadcast equality ``(x[..., None] == t).any(-1)``;
  ``cumsum`` on int64 (cache positions, position ids; "support has been added in macOS 13.3") → computed in int32
  and cast back, exact while values stay < 2^31 (ours are < 600). Neither changes a result; both are unit-tested
  against the reference op. The patches are process-local to the server.
- ``/health`` turns 200 only after the weights are loaded *and* a warm-up generation has run (MPS/CUDA kernels
  compiled, allocator warm).
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

from llmserve import prompts
from llmserve.backends.api import FifoEngine, Job
from llmserve.config import HfSequentialBackendConfig, ModelConfig

DTYPES = {"float16": "float16", "float32": "float32", "auto": "auto"}
WARMUP_SENTENCE = "The weather was pleasant, so we walked to the market."


def isin_eq(elements, test_elements):
    """torch.isin(elements, test_elements) via broadcast equality: works for integer tensors on any device."""
    import torch

    t = torch.as_tensor(test_elements, device=elements.device).reshape(-1)
    return (elements.unsqueeze(-1) == t).any(-1)


def old_macos() -> bool:
    import platform
    import sys

    return sys.platform == "darwin" and int((platform.mac_ver()[0] or "14").split(".")[0]) < 14


def patch_for_old_macos() -> bool:
    """macOS < 14 only: exact replacements for int64 isin/cumsum on MPS (see module docstring)."""
    if not old_macos():
        return False
    import importlib

    import torch

    if not getattr(torch.Tensor.cumsum, "_llmserve_patched", False):
        orig_method, orig_fn = torch.Tensor.cumsum, torch.cumsum

        def cumsum_method(self, *a, **kw):
            if self.device.type == "mps" and self.dtype == torch.int64 and "dtype" not in kw:
                return orig_method(self.to(torch.int32), *a, **kw).to(torch.int64)
            return orig_method(self, *a, **kw)

        def cumsum_fn(x, *a, **kw):
            return cumsum_method(x, *a, **kw) if isinstance(x, torch.Tensor) else orig_fn(x, *a, **kw)

        cumsum_method._llmserve_patched = True
        torch.Tensor.cumsum, torch.cumsum = cumsum_method, cumsum_fn

    for mod in ("transformers.pytorch_utils", "transformers.generation.utils",
                "transformers.generation.stopping_criteria",
                "transformers.generation.logits_process", "transformers.generation.candidate_generator"):
        m = importlib.import_module(mod)
        if hasattr(m, "isin_mps_friendly"):
            m.isin_mps_friendly = isin_eq
    return True


class DeltaStreamer:
    """transformers streamer that emits the new text after every generated token."""

    def __init__(self, tokenizer, emit, on_token=None) -> None:
        self.tok, self.emit, self.on_token = tokenizer, emit, on_token
        self.ids: list[int] = []
        self.sent = ""
        self.prompt_seen = False

    def put(self, value) -> None:
        if not self.prompt_seen:  # generate() first passes the prompt ids
            self.prompt_seen = True
            return
        self.ids.extend(int(x) for x in value.reshape(-1).tolist())
        if self.on_token:
            self.on_token()
        self._flush(final=False)

    def end(self) -> None:
        self._flush(final=True)

    def _flush(self, final: bool) -> None:
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if not final and text.endswith("�"):
            return  # an incomplete multi-byte character: wait for the next token
        if len(text) > len(self.sent) and (final or text.startswith(self.sent)):
            # (if decoding ever rewrote earlier characters, the final flush still sends the rest by length)
            self.emit(text[len(self.sent):])
            self.sent = text


def load_hf(cfg, mcfg: ModelConfig) -> tuple:
    """Load tokenizer and model for an HF backend (``cfg``: device, attn_implementation) with pure-greedy generation
    settings. Returns (tokenizer, model, generation_config, load_info). Shared by hf_sequential and hf_batched, so
    both run the same weights, dtype, attention kernel and decoding settings."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = cfg.device
    if dev == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device mps requested but MPS is not available")
    if dev == "mps" and patch_for_old_macos():
        print(f"{cfg.name}: macOS < 14: exact int64 isin/cumsum replacements active on MPS", flush=True)
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device cuda requested but CUDA is not available")
    t0 = time.perf_counter()
    rev = mcfg.revision
    tok = AutoTokenizer.from_pretrained(mcfg.tokenizer or mcfg.id, revision=rev)
    dtype = getattr(torch, mcfg.dtype) if mcfg.dtype != "auto" else "auto"
    model = AutoModelForCausalLM.from_pretrained(mcfg.id, revision=rev, dtype=dtype,
                                                 attn_implementation=cfg.attn_implementation)
    model.to(dev).eval()
    g = model.generation_config
    g.do_sample, g.temperature, g.top_p, g.top_k, g.repetition_penalty = False, None, None, None, 1.0
    if g.pad_token_id is None:
        g.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    n_params = sum(p.numel() for p in model.parameters())
    w_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    info = {"load_s": time.perf_counter() - t0, "n_params": n_params, "weight_bytes": w_bytes,
            "dtype": str(next(model.parameters()).dtype), "device": dev,
            "attn_implementation": cfg.attn_implementation, "eos_token_id": g.eos_token_id}
    return tok, model, g, info


class HfSequentialEngine(FifoEngine):
    def __init__(self, cfg: HfSequentialBackendConfig, model: ModelConfig) -> None:
        super().__init__()
        self.cfg, self.mcfg = cfg, model
        self.served_model = model.id
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="torch")
        self.tok = self.model = self.gen_cfg = None
        self.load_info: dict = {}
        self.ready_for_profiling = False  # the warm-up generation is never profiled

    # --- torch-thread functions ------------------------------------------------------------------------------

    def _load(self) -> None:
        dev, rev = self.cfg.device, self.mcfg.revision
        self.tok, self.model, self.gen_cfg, self.load_info = load_hf(self.cfg, self.mcfg)
        t0 = time.perf_counter() - self.load_info["load_s"]
        n_params, w_bytes = self.load_info["n_params"], self.load_info["weight_bytes"]
        # warm-up: one full-length prompt, a few tokens
        prompt = prompts.default_prompt()
        msgs = prompts.build_messages(WARMUP_SENTENCE, prompt)
        self._generate(msgs, 16, emit=lambda s: None, cancelled=lambda: False)
        self._sync()
        self.load_info["warm_s"] = time.perf_counter() - t0 - self.load_info["load_s"]
        if self.profile:
            self.make_profiler()  # created on the torch thread, which also ticks and saves it
            self.ready_for_profiling = True
            self.load_info["profile"] = dict(self.profile)
        print(f"hf_sequential: loaded {self.mcfg.id}@{rev} on {dev} ({n_params / 1e6:.0f} M params, "
              f"{w_bytes / 2**30:.2f} GiB, {self.load_info['dtype']}) in {self.load_info['load_s']:.1f} s, "
              f"warm-up {self.load_info['warm_s']:.1f} s", flush=True)

    def _sync(self) -> None:
        import torch

        if self.cfg.device == "cuda":
            torch.cuda.synchronize()
        elif self.cfg.device == "mps":
            torch.mps.synchronize()

    def _generate(self, messages, max_tokens, emit, cancelled) -> dict:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return cancelled()

        text = prompts.render(self.tok, messages, dict(self.mcfg.chat_template_kwargs))
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.cfg.device)
        prof = self.profiler if self.ready_for_profiling else None
        streamer = DeltaStreamer(self.tok, emit, on_token=prof.tick if prof else None)
        with torch.inference_mode():
            out = self.model.generate(**enc, generation_config=self.gen_cfg, max_new_tokens=max_tokens,
                                      streamer=streamer, stopping_criteria=StoppingCriteriaList([Cancel()]))
        n_in = enc["input_ids"].shape[1]
        gen = out[0, n_in:].tolist()
        eos = self.gen_cfg.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        hit_eos = bool(gen) and gen[-1] in eos
        return {"n_in": n_in, "n_new": len(gen), "hit_eos": hit_eos}

    # --- engine interface ------------------------------------------------------------------------------------

    async def load(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self.pool, self._load)

    async def close_profiler(self) -> None:
        if self.profiler is not None:  # on the torch thread, after any running generate
            await asyncio.get_running_loop().run_in_executor(self.pool, self.profiler.close)

    async def run(self, job: Job) -> None:
        loop = asyncio.get_running_loop()
        t_start = time.perf_counter()

        def emit(s: str) -> None:
            loop.call_soon_threadsafe(job.emit, s)

        res = await loop.run_in_executor(self.pool, self._generate, job.messages, job.max_tokens, emit,
                                         lambda: job.cancelled)
        job.n_tokens = res["n_new"]
        job.finish_reason = "abort" if job.cancelled else ("stop" if res["hit_eos"] else "length")
        print(f"req done: wait {t_start - job.t_enqueue:.3f} s, n_in {res['n_in']}, n_new {res['n_new']}, "
              f"gen {time.perf_counter() - t_start:.3f} s, finish {job.finish_reason}", flush=True)

    def device_memory(self) -> dict | None:
        try:
            import torch

            if self.cfg.device == "mps":
                return {"device": "mps", "allocated_mb": torch.mps.current_allocated_memory() / 2**20,
                        "driver_mb": torch.mps.driver_allocated_memory() / 2**20}
            if self.cfg.device == "cuda":
                return {"device": "cuda", "allocated_mb": torch.cuda.memory_allocated() / 2**20,
                        "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
                        "reserved_mb": torch.cuda.memory_reserved() / 2**20}
        except Exception:
            return None
        return None

    def stats(self) -> dict:
        return {**super().stats(), "model": self.mcfg.id, "load": self.load_info}
