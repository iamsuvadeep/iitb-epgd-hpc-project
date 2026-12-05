"""LLM backends. ``build_engine`` maps a backend config to its engine (ARCH 1: a config change switches backends)."""

from __future__ import annotations

from pathlib import Path


def build_engine(backend, root: Path, profile: dict | None = None):
    """``profile``: {"dir", "start_s", "duration_s"} opens one torch.profiler window under load (SPEC 8.1)."""
    from llmserve.config import FakeBackendConfig, HfBatchedBackendConfig, HfSequentialBackendConfig, load_model

    if isinstance(backend, FakeBackendConfig):
        from llmserve.backends.fake import FakeEngine, SteppedFakeEngine

        eng = SteppedFakeEngine(backend) if backend.engine == "stepped" else FakeEngine(backend)
    elif isinstance(backend, HfSequentialBackendConfig):
        from llmserve.backends.hf_sequential import HfSequentialEngine

        eng = HfSequentialEngine(backend, load_model(root / backend.model))
    elif isinstance(backend, HfBatchedBackendConfig):
        from llmserve.backends.hf_batched import BatchedEngine

        eng = BatchedEngine(backend, load_model(root / backend.model))
    else:
        raise ValueError(f"no engine for backend {backend!r}")
    eng.profile = profile
    return eng
