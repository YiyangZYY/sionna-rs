"""Bounded scheduling of independent Sionna RT-style planar coverage requests."""

from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from queue import Full
from threading import Lock
from time import perf_counter

from ..radio_map_solvers.coverage_map import CoverageMap
from ..scene import Scene
from .continuous_coverage import drain
from .coverage_profiles import prepare_profiles
from .engine import _devices, _frame_inputs


class EnginePool:
    """Run concurrent requests against prepared planar coverage profiles.

    Each device group owns an Engine per profile. Named profiles override
    default options, including scene and max_batch_size. Idle groups start
    with the oldest request and batch only compatible frames. adaptive=True
    uses measured service times to select idle groups and batch sizes.
    With continuous=True, sampled profiles admit waiting frames between
    TX batches. max_batch_size limits active frames in each device group.
    Inputs are copied to CPU on submission.
    Results live on the group's first device. Use a context manager to drain
    accepted requests and release the graphs.
    """

    def __init__(self, scene: Scene, *, devices=None, devices_per_worker=1, max_batch_size=1,
                 max_pending=32, profiles=None, adaptive=False, continuous=False, **options):
        if not isinstance(scene, Scene):
            raise TypeError("Expected a Scene")
        if type(adaptive) is not bool:
            raise TypeError("adaptive must be a bool")
        if options.get("distributed"):
            raise ValueError("EnginePool owns local devices and cannot use distributed=True")
        for name, value in (("devices_per_worker", devices_per_worker),
                            ("max_batch_size", max_batch_size), ("max_pending", max_pending)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        selected = _devices(scene, devices, False, limit_by_tx=False)
        if len(selected) % devices_per_worker:
            raise ValueError("devices_per_worker must divide the number of devices")
        self.groups = tuple(selected[i:i + devices_per_worker]
                            for i in range(0, len(selected), devices_per_worker))
        self._adaptive = adaptive
        self.tuning = ()
        self._full_batches_only = adaptive
        self._profiles = prepare_profiles(scene, self.groups, profiles, max_batch_size,
                                          dict(options, continuous=continuous))
        default = self._profiles["default"]
        self._workers = default.workers
        self.max_batch_size = self._workers[0].batch_size
        self.tx_names = self._workers[0].engine.tx_names
        self._positions = default.positions
        self._idle = deque(range(len(self.groups)))
        self._queue = deque()
        self._lock = Lock()
        self._closed = False
        self._limit = max_pending
        self._executor = ThreadPoolExecutor(max_workers=len(self.groups), thread_name_prefix="coverage")

    @classmethod
    def tune(cls, scene: Scene, *, concurrency, devices="auto", max_batch_size=4,
             max_pending=32, repeats=3, **options):
        """Time feasible group and batch sizes, then open a fresh pool for the fastest.

        Set concurrency to the expected number of outstanding requests.
        Inspect tuning for per-candidate measurements and skipped budgets.
        Tuned pools dispatch single frames immediately below the chosen batch size.
        """
        from .coverage_tuning import tune_pool

        return tune_pool(cls, scene, concurrency, devices, max_batch_size, max_pending, repeats, **options)

    def _check_open(self):
        if self._closed:
            raise RuntimeError("EnginePool is closed")

    def submit(self, positions=None, *, powers_dbm=None, profile="default") -> Future[CoverageMap]:
        """Snapshot one frame. Raise queue.Full when the waiting queue is full."""
        return self._enqueue(profile, *self._inputs(profile, positions, powers_dbm, sequence=False))

    def _inputs(self, profile, positions, powers_dbm, *, sequence):
        with self._lock:
            self._check_open()
            if not isinstance(profile, str) or profile not in self._profiles:
                raise ValueError(f"Unknown coverage profile {profile!r}")
            config = self._profiles[profile]
            pos, power = config.positions, config.powers
        return _frame_inputs(config.input_scene, pos, power, positions, powers_dbm, sequence=sequence)

    def _enqueue(self, profile, pos, powers):
        with self._lock:
            self._check_open()
            if len(self._queue) >= self._limit:
                for _ in range(len(self._queue)):
                    job = self._queue.popleft()
                    if job[0].cancelled():
                        job[0].set_running_or_notify_cancel()  # Wake wait() and as_completed().
                    else:
                        self._queue.append(job)
                if len(self._queue) >= self._limit:
                    raise Full("EnginePool waiting queue is full")
            future = Future()
            self._queue.append((future, profile, (pos.detach().clone(), powers.detach().clone())))
            if self._idle:
                config = self._profiles[self._queue[0][1]]
                index = config.idle_group(self._idle) if self._adaptive else self._idle.popleft()
                self._executor.submit(self._drain, index)
        return future

    def simulate(self, positions, *, powers_dbm=None, profile="default") -> Iterator[CoverageMap]:
        """Yield results in input order with at most max_pending futures in flight.

        Supply [frames, TX, 3] metres and scalar, [TX] or [frames, TX] dBm.
        Keep inputs unchanged. Use submit() for concurrent producers.
        """
        frames, powers = self._inputs(profile, positions, powers_dbm, sequence=True)
        pending = deque()
        try:
            for i, pos in enumerate(frames):
                if len(pending) == self._limit:
                    yield pending.popleft().result()
                pending.append(self._enqueue(profile, pos, powers[i] if powers.ndim == 2 else powers))
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()

    def _take(self, index):
        while self._queue:
            future, name, frame = self._queue.popleft()
            if not future.set_running_or_notify_cancel():
                continue
            config = self._profiles[name]
            history = config.history[index]
            capacity = history.next_size() if self._adaptive else history.capacity
            jobs = [(future, frame)]
            if config.workers[index].continuous is not None:
                return config, jobs
            if capacity == 1 or (self._full_batches_only and len(self._queue) < capacity - 1):
                return config, jobs
            if self._full_batches_only and len(self._profiles) > 1:
                matches = sum(key == name and not job.cancelled() for job, key, _ in self._queue)
                if matches < capacity - 1:
                    return config, jobs
            # Leave other profiles in order. Never wait for a batch to fill.
            skipped = deque()
            while self._queue and len(jobs) < capacity:
                other, key, inputs = self._queue.popleft()
                if key != name:
                    skipped.append((other, key, inputs))
                elif other.set_running_or_notify_cancel():
                    jobs.append((other, inputs))
            self._queue.extendleft(reversed(skipped))
            return config, jobs
        return None, []

    def _drain(self, index):
        while True:
            with self._lock:
                config, jobs = self._take(index)
                if not jobs:
                    self._idle.append(index)
                    return
            if config.workers[index].continuous is not None:
                drain(self, config, index, jobs)
            elif self._full_batches_only and 1 < len(jobs) < config.workers[index].batch_size:
                for job in jobs:
                    self._dispatch(config, index, [job])
            else:
                self._dispatch(config, index, jobs)

    def _dispatch(self, config, index, jobs):
        worker = config.workers[index]
        start = perf_counter()
        try:
            results = worker.solve([frame for _, frame in jobs])
        except Exception as error:
            for future, _ in jobs:
                future.set_exception(error)
        else:
            elapsed_ms = (perf_counter() - start) * 1000
            with self._lock:
                config.history[index].observe(len(jobs), elapsed_ms)
            for (future, _), result in zip(jobs, results, strict=True):
                future.set_result(result)

    @property
    def stats(self):
        """Snapshot of per-profile group counts and smoothed service times."""
        with self._lock:
            return {name: tuple(map(replace, config.history)) for name, config in self._profiles.items()}

    @property
    def completed(self) -> tuple[int, ...]:
        """Successful frame counts in device group order."""
        with self._lock:
            groups = zip(*(p.history for p in self._profiles.values()), strict=True)
            return tuple(sum(h.completed for h in group) for group in groups)

    @property
    def batches(self) -> tuple[int, ...]:
        """Successful dispatch counts in device group order."""
        with self._lock:
            groups = zip(*(p.history for p in self._profiles.values()), strict=True)
            return tuple(sum(h.batches for h in group) for group in groups)

    def close(self):
        """Stop admission, wait for accepted requests and release resident buffers."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)
        with self._lock:
            for config in self._profiles.values():
                config.close()
            self._positions = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
