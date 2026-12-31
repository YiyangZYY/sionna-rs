"""Bounded scheduling of independent Sionna RT-style planar LoS requests."""

from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Full
from threading import Lock

from ..radio_map_solvers.coverage_map import CoverageMap
from ..scene import Scene
from .coverage_worker import CoverageWorker
from .engine import _devices, _frame_inputs


class EnginePool:
    """Run concurrent requests against a fixed deployment.

    Each disjoint device group owns an Engine. Idle groups pull waiting
    frames in arrival order, up to max_batch_size at once. One frame starts
    immediately when a group is free. Inputs are copied to CPU on submission.
    Results live on the group's first device. Use a context manager to drain
    accepted requests and release the graphs.
    """

    def __init__(self, scene: Scene, *, devices=None, devices_per_worker=1, max_batch_size=1,
                 max_pending=32, **options):
        if not isinstance(scene, Scene):
            raise TypeError("Expected a Scene")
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
        self.max_batch_size = max_batch_size
        self.tuning = ()
        self._full_batches_only = False
        # CUDA capture must finish before any worker starts launching kernels.
        self._workers = [CoverageWorker(scene, group, max_batch_size, **options) for group in self.groups]
        engine = self._workers[0].engine
        self.tx_names = engine.tx_names
        self._input_scene = Scene(dtype=scene.dtype)
        self._positions = engine._positions.cpu()
        self._powers = engine._powers.cpu()
        self._idle = deque(range(len(self.groups)))
        self._queue = deque()
        self._lock = Lock()
        self._closed = False
        self._limit = max_pending
        self._counts = [0] * len(self.groups)
        self._batches = [0] * len(self.groups)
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

    def submit(self, positions=None, *, powers_dbm=None) -> Future[CoverageMap]:
        """Snapshot one frame. Raise queue.Full when the waiting queue is full."""
        return self._enqueue(*self._inputs(positions, powers_dbm, sequence=False))

    def _inputs(self, positions, powers_dbm, *, sequence):
        with self._lock:
            self._check_open()
            pos, power = self._positions, self._powers
        return _frame_inputs(self._input_scene, pos, power, positions, powers_dbm, sequence=sequence)

    def _enqueue(self, pos, powers):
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
            self._queue.append((future, (pos.detach().clone(), powers.detach().clone())))
            if self._idle:
                self._executor.submit(self._drain, self._idle.popleft())
        return future

    def simulate(self, positions, *, powers_dbm=None) -> Iterator[CoverageMap]:
        """Yield results in input order with at most max_pending futures in flight.

        Supply [frames, TX, 3] metres and scalar, [TX] or [frames, TX] dBm.
        Keep inputs unchanged. Use submit() for concurrent producers.
        """
        frames, powers = self._inputs(positions, powers_dbm, sequence=True)
        pending = deque()
        try:
            for i, pos in enumerate(frames):
                if len(pending) == self._limit:
                    yield pending.popleft().result()
                pending.append(self._enqueue(pos, powers[i] if powers.ndim == 2 else powers))
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()

    def _drain(self, index):
        worker = self._workers[index]
        while True:
            jobs = []
            with self._lock:
                capacity = worker.batch_size
                if self._full_batches_only and len(self._queue) < capacity:
                    capacity = 1
                while self._queue and len(jobs) < capacity:
                    future, frame = self._queue.popleft()
                    if future.set_running_or_notify_cancel():
                        jobs.append((future, frame))
                if not jobs:
                    self._idle.append(index)
                    return
            if self._full_batches_only and 1 < len(jobs) < worker.batch_size:
                # Cancellation may leave a partial batch after the length check.
                for job in jobs:
                    self._dispatch(index, [job])
            else:
                self._dispatch(index, jobs)

    def _dispatch(self, index, jobs):
        worker = self._workers[index]
        try:
            results = worker.solve([frame for _, frame in jobs])
        except Exception as error:
            for future, _ in jobs:
                future.set_exception(error)
        else:
            with self._lock:
                self._counts[index] += len(jobs)
                self._batches[index] += 1
            for (future, _), result in zip(jobs, results, strict=True):
                future.set_result(result)

    @property
    def completed(self) -> tuple[int, ...]:
        """Successful frame counts in device group order."""
        with self._lock:
            return tuple(self._counts)

    @property
    def batches(self) -> tuple[int, ...]:
        """Successful dispatch counts in device group order."""
        with self._lock:
            return tuple(self._batches)

    def close(self):
        """Stop admission, wait for accepted requests and release resident buffers."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)
        with self._lock:
            for worker in self._workers:
                worker.close()
            self._workers.clear()
            self._positions = self._powers = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
