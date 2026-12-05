"""Fake continuous-batching engine (P6-AC0(b) A/B server): every active stream gets one token per global step."""

import asyncio
import time

import pytest

from llmserve import config
from llmserve.backends import api, build_engine, fake

MSGS = [{"role": "user", "content": "hello"}]


def cfg(**kw):
    d = {"name": "fake", "port": 8100, "prefill_ms": 20, "per_token_ms": 10, "output_tokens": 5,
         "engine": "stepped", "step_ms_per_seq": 0.0}
    d.update(kw)
    return config.FakeBackendConfig(**d)


def test_config_rules():
    assert config.FakeBackendConfig(name="fake", port=8100, prefill_ms=1, per_token_ms=1,
                                    output_tokens=1).engine == "sequential"
    with pytest.raises(ValueError, match="stepped"):
        config.FakeBackendConfig(name="fake", port=8100, prefill_ms=1, per_token_ms=1, output_tokens=1,
                                 step_ms_per_seq=1.0)
    assert isinstance(build_engine(cfg(), root=None), fake.SteppedFakeEngine)


async def _collect(eng, job):
    times = []
    while True:
        item = await job.out.get()
        if item is api._END:
            return times
        times.append(time.perf_counter())


def test_two_streams_run_concurrently_in_shared_steps():
    async def main():
        eng = fake.SteppedFakeEngine(cfg(output_tokens=5))
        await eng.start()
        t0 = time.perf_counter()
        a = api.Job(messages=MSGS, max_tokens=256)
        b = api.Job(messages=MSGS, max_tokens=256)
        eng.submit(a)
        eng.submit(b)
        ta, tb = await asyncio.gather(_collect(eng, a), _collect(eng, b))
        st = eng.stats()
        await eng.stop()
        return t0, ta, tb, a, st

    t0, ta, tb, a, st = asyncio.run(main())
    assert len(ta) == len(tb) == 5 and a.finish_reason == "stop"
    assert ta[0] - t0 == pytest.approx(0.020, abs=0.008)  # first token after prefill, own timer
    # both streams finish in ~prefill + 4 steps, i.e. concurrently, not one after the other (2 x that)
    assert max(ta[-1], tb[-1]) - t0 < 0.020 + 4 * 0.010 + 0.025
    assert st["max_in_system"] == 2 and st["requests_done"] == 2 and st["tokens_generated"] == 10


def test_step_period_grows_with_active_streams():
    async def main(n):
        eng = fake.SteppedFakeEngine(cfg(prefill_ms=1, per_token_ms=5, step_ms_per_seq=5, output_tokens=11))
        await eng.start()
        jobs = [api.Job(messages=MSGS, max_tokens=256) for _ in range(n)]
        for j in jobs:
            eng.submit(j)
        ts = await asyncio.gather(*[_collect(eng, j) for j in jobs])
        await eng.stop()
        return (ts[0][-1] - ts[0][0]) / 10

    one, three = asyncio.run(main(1)), asyncio.run(main(3))
    assert one == pytest.approx(0.010, abs=0.003)  # 5 + 5 x 1
    assert three == pytest.approx(0.020, abs=0.004)  # 5 + 5 x 3


def test_max_tokens_cut_is_length():
    async def main():
        eng = fake.SteppedFakeEngine(cfg(output_tokens=5))
        await eng.start()
        j = api.Job(messages=MSGS, max_tokens=2)
        eng.submit(j)
        t = await _collect(eng, j)
        await eng.stop()
        return t, j

    t, j = asyncio.run(main())
    assert len(t) == 2 and j.finish_reason == "length"
