"""Worker-count bound and the equal split of corrector settings over workers."""

from __future__ import annotations

import multiprocessing as mp
import resource
import threading
import time

import pytest

from accelmo import config
from accelmo.config import WorkerRuntime, machine_worker_limit
from accelmo.fitting.pool import WorkerPool
from accelmo.fitting.protocol import WorkerChannels, distribute


def test_distribute_balances_total_cost():
    costs = [5, 5, 5, 1, 1, 1, 1, 1, 1]
    groups = distribute(costs, 3)

    totals = [sum(costs[i] for i in group) for group in groups]
    assert max(totals) - min(totals) <= 1
    assert sorted(i for group in groups for i in group) == list(range(len(costs)))


def test_distribute_keeps_every_setting_whole_and_drops_empty_workers():
    groups = distribute([3, 2], 5)

    assert sorted(len(group) for group in groups) == [1, 1]


def test_limit_is_the_cpu_count_on_a_normal_host(monkeypatch):
    monkeypatch.setattr(config.os, "sched_getaffinity", lambda _pid: set(range(16)))
    monkeypatch.setattr(
        config.resource, "getrlimit", lambda _which: (1_000_000, resource.RLIM_INFINITY)
    )

    assert machine_worker_limit() == (16, "cpus")


def test_limit_is_the_open_file_bound_on_a_large_host(monkeypatch):
    monkeypatch.setattr(config.os, "sched_getaffinity", lambda _pid: set(range(1000)))
    monkeypatch.setattr(
        config.resource, "getrlimit", lambda _which: (1_000_000, resource.RLIM_INFINITY)
    )

    limit, reason = machine_worker_limit()
    assert reason == "open files"
    assert limit < 250


def test_a_low_file_limit_lowers_the_bound(monkeypatch):
    monkeypatch.setattr(config.os, "sched_getaffinity", lambda _pid: set(range(64)))
    monkeypatch.setattr(config.resource, "getrlimit", lambda _which: (256, 256))

    assert machine_worker_limit() == (48, "open files")


@pytest.mark.parametrize("max_busy", [1, 3, 8])
def test_request_each_never_has_more_than_max_busy_workers_computing(max_busy):
    pipes = [mp.Pipe() for _ in range(8)]
    lock, busy, peak = threading.Lock(), [0], [0]

    def serve(conn):
        message = conn.recv()
        with lock:
            busy[0] += 1
            peak[0] = max(peak[0], busy[0])
        time.sleep(0.02)
        with lock:
            busy[0] -= 1
        conn.send(10 * message)

    threads = [threading.Thread(target=serve, args=(child,)) for _, child in pipes]
    for thread in threads:
        thread.start()
    channels = WorkerChannels([parent for parent, _ in pipes], [None] * 8, max_busy)

    assert channels.request_each(list(range(8))) == [10 * i for i in range(8)]
    for thread in threads:
        thread.join()
    assert peak[0] <= max_busy


def test_worker_limit_defaults_to_and_is_clipped_at_the_machine_limit():
    limit, _ = machine_worker_limit()
    assert WorkerRuntime().worker_limit == limit
    assert WorkerRuntime(limit + 5).worker_limit == limit
    assert WorkerRuntime(1).worker_limit == 1


def _idle_worker(conn, _worker_id: int) -> mp.Process:
    return mp.Process(target=conn.recv)


def test_a_pool_refuses_more_workers_than_the_open_file_bound(monkeypatch):
    soft = config.FD_RESERVE + 2 * config.FDS_PER_WORKER
    monkeypatch.setattr(config.resource, "getrlimit", lambda _which: (soft, soft))
    pool = WorkerPool()
    try:
        pool.spawn(_idle_worker, 0)
        pool.spawn(_idle_worker, 1)
        with pytest.raises(ValueError, match="open-file bound of 2"):
            pool.spawn(_idle_worker, 2)
    finally:
        pool.stop()
