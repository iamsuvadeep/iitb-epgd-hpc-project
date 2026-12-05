"""O1 scheduler policies (P4-AC1), pure logic on a fake clock: batch formation, timeouts, ordering, no starvation.

Definitions (backends/hf_batched.py):
- **static(B, timeout)**: batches form on the *arrival* side. Arriving requests fill an open batch; it closes when it
  holds B requests, or once ``timeout`` has passed since its first request arrived. Closed batches wait in FIFO
  order and run one at a time, each to completion, whatever the GPU is doing when they close.
- **dynamic(max_batch, max_wait)**: the batch forms on the *dispatch* side. When the GPU is free, take up to
  ``max_batch`` of the oldest waiting requests; if fewer are waiting, dispatch once the oldest has waited
  ``max_wait``.
Both are request-level: a running batch never admits a request.
"""

import random

import pytest

from llmserve.backends.hf_batched import DynamicPolicy, StaticPolicy, make_policy


class J:
    """A stand-in job."""

    def __init__(self, k):
        self.k, self.cancelled = k, False

    def __repr__(self):
        return f"J{self.k}"


def ks(batch):
    return [j.k for j in batch] if batch is not None else None


# --- static ------------------------------------------------------------------------------------------------------

def test_static_closes_at_batch_size():
    p = StaticPolicy(batch_size=3, timeout_s=1.0)
    for k, t in enumerate([0.0, 0.1, 0.2]):
        p.add(J(k), t)
    assert ks(p.next_batch(0.2)) == [0, 1, 2]
    assert p.next_batch(0.2) is None and p.waiting() == 0


def test_static_timeout_closes_a_partial_batch():
    p = StaticPolicy(batch_size=4, timeout_s=1.0)
    p.add(J(0), 0.0)
    p.add(J(1), 0.5)
    assert p.next_batch(0.99) is None
    assert p.next_deadline(0.99) == pytest.approx(1.0)  # first arrival + timeout
    assert ks(p.next_batch(1.0)) == [0, 1]


def test_static_batches_close_while_the_gpu_is_busy_and_stay_separate():
    """Arrival-side formation: a batch that timed out during a long GPU run stays closed; later arrivals start a new
    batch. When the GPU frees up, the closed batches run one by one (dynamic would merge them)."""
    p = StaticPolicy(batch_size=4, timeout_s=1.0)
    p.add(J(0), 0.0)
    p.add(J(1), 0.4)  # GPU busy the whole time: next_batch is not called until t = 5
    p.add(J(2), 1.5)  # arrives after J0's batch timed out (at 1.0) -> new batch
    p.add(J(3), 1.6)
    p.add(J(4), 3.0)  # after the second batch timed out (at 2.5) -> third batch
    assert ks(p.next_batch(5.0)) == [0, 1]
    assert ks(p.next_batch(5.0)) == [2, 3]
    assert ks(p.next_batch(5.0)) == [4]
    assert p.next_batch(5.0) is None


def test_static_deadline_is_now_when_a_closed_batch_waits():
    p = StaticPolicy(batch_size=2, timeout_s=10.0)
    p.add(J(0), 0.0)
    p.add(J(1), 0.1)
    assert p.next_deadline(0.2) == 0.2
    assert StaticPolicy(batch_size=2, timeout_s=1.0).next_deadline(0.0) is None  # empty: sleep until an arrival


# --- dynamic -----------------------------------------------------------------------------------------------------

def test_dynamic_takes_everything_waiting_up_to_max_batch():
    p = DynamicPolicy(max_batch=3, max_wait_s=0.0)
    for k in range(5):
        p.add(J(k), 0.1 * k)
    assert ks(p.next_batch(1.0)) == [0, 1, 2]
    assert ks(p.next_batch(1.0)) == [3, 4]
    assert p.next_batch(1.0) is None


def test_dynamic_waits_up_to_max_wait_for_company():
    p = DynamicPolicy(max_batch=4, max_wait_s=0.050)
    p.add(J(0), 1.000)
    assert p.next_batch(1.010) is None
    assert p.next_deadline(1.010) == pytest.approx(1.050)
    p.add(J(1), 1.020)
    assert ks(p.next_batch(1.050)) == [0, 1]
    # a full batch goes at once, without waiting
    for k in range(2, 6):
        p.add(J(k), 2.0)
    assert p.next_deadline(2.0) == 2.0 and ks(p.next_batch(2.0)) == [2, 3, 4, 5]


def test_dynamic_merges_what_static_would_split():
    """Same arrivals as the static test above: dynamic forms one batch when the GPU frees up."""
    p = DynamicPolicy(max_batch=8, max_wait_s=0.0)
    for k, t in enumerate([0.0, 0.4, 1.5, 1.6, 3.0]):
        p.add(J(k), t)
    assert ks(p.next_batch(5.0)) == [0, 1, 2, 3, 4]


def test_max_wait_zero_dispatches_a_lone_request_immediately():
    p = DynamicPolicy(max_batch=8, max_wait_s=0.0)
    p.add(J(0), 3.0)
    assert ks(p.next_batch(3.0)) == [0]


# --- shared properties -------------------------------------------------------------------------------------------

def test_cancelled_jobs_are_dropped_at_dispatch():
    for p in (StaticPolicy(batch_size=3, timeout_s=10.0), DynamicPolicy(max_batch=3, max_wait_s=0.0)):
        a, b, c = J(0), J(1), J(2)
        for j in (a, b, c):
            p.add(j, 0.0)
        b.cancelled = True
        assert ks(p.next_batch(0.0)) == [0, 2]
        assert p.dropped == 1


@pytest.mark.parametrize("policy", [lambda: StaticPolicy(batch_size=5, timeout_s=0.3),
                                    lambda: DynamicPolicy(max_batch=5, max_wait_s=0.02)])
def test_fifo_order_and_no_starvation_under_heavy_load(policy):
    """Simulate a GPU that runs each batch for 1 s under arrivals at 20 req/s (far above what it can serve):
    - dispatch order equals arrival order (FIFO across and within batches: no request is overtaken);
    - every request is eventually dispatched (no starvation), and no batch exceeds its size limit;
    - under overload the batches are (mostly) full. Static still closes a few partial batches: with 6 arrivals
      expected per 0.3 s timeout window, a Poisson gap sometimes lets the timeout fire first."""
    p = policy()
    rng = random.Random(1)
    t, arrivals = 0.0, []
    while t < 20:
        t += rng.expovariate(20.0)
        arrivals.append(t)
    clock, nxt, order, sizes = 0.0, 0, [], []
    while len(order) < len(arrivals):
        while nxt < len(arrivals) and arrivals[nxt] <= clock:  # arrivals during the last GPU run
            p.add(J(nxt), arrivals[nxt])
            nxt += 1
        b = p.next_batch(clock)
        if b is None:
            dl = p.next_deadline(clock)
            clock = min(x for x in (dl, arrivals[nxt] if nxt < len(arrivals) else None) if x is not None)
            continue
        order.extend(ks(b))
        sizes.append(len(b))
        clock += 1.0  # the batch runs to completion; nothing joins it
    assert order == list(range(len(arrivals)))
    assert max(sizes) <= 5
    assert sum(s == 5 for s in sizes) >= 0.8 * len(sizes)  # overloaded: batches are mostly full


def test_make_policy_from_config():
    from llmserve.config import BatchPolicyDynamic, BatchPolicyStatic

    s = make_policy(BatchPolicyStatic(kind="static", batch_size=8, timeout_ms=500))
    assert isinstance(s, StaticPolicy) and s.batch_size == 8 and s.timeout_s == 0.5 and s.max_batch == 8
    d = make_policy(BatchPolicyDynamic(kind="dynamic", max_batch=16, max_wait_ms=0))
    assert isinstance(d, DynamicPolicy) and d.max_batch == 16 and d.max_wait_s == 0.0
