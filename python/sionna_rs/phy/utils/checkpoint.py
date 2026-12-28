"""Local, batch-boundary checkpoints for the Sionna 2.2.1-style sim_ber loop."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


@dataclass(frozen=True)
class SimCheckpoint:
    """Checkpoint a stateless PyTorch Monte Carlo experiment to one local file.

    Give each model configuration a unique `run_id`. Use the same ID and
    `resume=True` to continue. One process owns the file throughout a sweep.
    In addition to the default CPU and initialized CUDA generators, pass
    any private torch.Generator instances in a fixed order.
    """

    path: str | Path
    run_id: str
    every: int = 100
    resume: bool = False
    generators: tuple[torch.Generator, ...] = ()

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a nonempty string")
        if type(self.every) is not int or self.every <= 0:
            raise ValueError("every must be a positive integer")
        if not isinstance(self.resume, bool):
            raise ValueError("resume must be a boolean")
        if not isinstance(self.generators, tuple) or not all(
            isinstance(g, torch.Generator) for g in self.generators
        ):
            raise ValueError("generators must contain torch.Generator instances")


class SweepFile:
    """Save counts, point cursor and matching RNG states in one atomic update."""

    def __init__(self, options: SimCheckpoint, points: torch.Tensor, **settings):
        self.path = Path(options.path)
        self.every = options.every
        self.resume = options.resume
        self.generators = [torch.default_generator]
        self.cuda = torch.cuda.is_initialized()
        if self.cuda:
            self.generators.extend(torch.cuda.default_generators)
        self.max_mc_iter = settings["max_mc_iter"]
        default_cuda = len(self.generators) - 1
        self.generators.extend(options.generators)
        self.settings = json.dumps(dict(
            format_version=1, run_id=options.run_id, torch_version=str(torch.__version__),
            ebno=points.tolist(), dtype=str(points.dtype), device=str(points.device),
            default_cuda=default_cuda,
            generators=[str(g.device) for g in self.generators], **settings,
        ), sort_keys=True, allow_nan=False)

    def start(self, totals, status) -> int:
        if not self.resume:
            self.save(0, totals, status, initial=True)
            return 0
        with np.load(self.path, allow_pickle=False) as data:
            if data["settings"].item() != self.settings:
                raise ValueError("checkpoint configuration differs from this sweep or run_id")
            counts = data["totals"]
            codes = data["status"]
            point = data["next_point"].item()
            if (counts.shape != totals.shape or counts.dtype != np.int64 or (counts < 0).any()
                    or codes.shape != (len(status),) or type(point) is not int
                    or not 0 <= point <= len(status)):
                raise ValueError("invalid checkpoint counters or cursor")
            bit_err, block_err, bits, blocks, batches = counts.T
            if (np.any(bit_err > bits) or np.any(block_err > blocks)
                    or np.any(block_err > bit_err) or np.any(blocks > bits)
                    or np.any(batches > self.max_mc_iter) or np.any(counts[point + 1:])
                    or np.any(codes[point:]) or (point < len(status) and batches[point] == self.max_mc_iter)):
                raise ValueError("inconsistent checkpoint counts")
            if status:
                status[:] = [type(status[0])(code) for code in codes]
            states = [torch.from_numpy(data[f"rng_{i}"]) for i in range(len(self.generators))]

        # Validate all states before touching the caller's generators.
        for gen, state in zip(self.generators, states, strict=True):
            torch.Generator(device=gen.device).set_state(state)
        for gen, state in zip(self.generators, states, strict=True):
            gen.set_state(state)
        totals[:] = counts
        return point

    def save(self, point, totals, status, *, initial=False):
        if self.cuda != torch.cuda.is_initialized():
            raise RuntimeError("Initialize CUDA before starting a checkpointed CUDA sweep")
        states = {f"rng_{i}": g.get_state().numpy() for i, g in enumerate(self.generators)}
        with TemporaryDirectory(dir=self.path.parent) as directory:
            temp = Path(directory) / "progress.npz"
            with temp.open("wb") as stream:
                np.savez(stream, settings=self.settings, next_point=point,
                         totals=totals, status=np.asarray(status, dtype=np.int64), **states)
                stream.flush()
                os.fsync(stream.fileno())
            if initial:
                # Exclusive creation must never overwrite an existing run.
                os.link(temp, self.path)
            else:
                os.replace(temp, self.path)
