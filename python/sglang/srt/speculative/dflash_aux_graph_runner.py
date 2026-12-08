from __future__ import annotations

import bisect
from typing import Callable, Sequence

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy

# append(target_hidden, cache_loc, positions, cache_loc_2d, commit_lens)
AuxAppendFn = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    None,
]


class DFlashAuxGraphRunner:
    """Pre-captured CUDA graphs for DFLASH decode draft-KV materialization,
    supporting one or more verify widths sharing the same static buffers and
    graph memory pool (adapted from SGLang PR #55462 + PR #55442)."""

    def __init__(
        self,
        append_fn: AuxAppendFn,
        *,
        capture_bs: Sequence[int],
        block_size: int,
        hidden_width: int,
        hidden_dtype: torch.dtype,
        device: torch.device,
        batched_small_copy: bool = False,
        extra_widths: Sequence[int] = (),
        wide_bs1_widths: Sequence[int] = (),
    ):
        self.capture_bs = sorted(set(int(bs) for bs in capture_bs))
        if not self.capture_bs or self.capture_bs[0] < 1:
            raise ValueError(f"DFLASH aux graph buckets must be positive: {capture_bs}")
        self.max_bs = self.capture_bs[-1]
        self.block_size = int(block_size)
        self.capture_widths = sorted(
            {self.block_size, *(int(w) for w in extra_widths if 1 <= int(w) <= self.block_size)},
            reverse=True,
        )
        self.wide_bs1_widths = tuple(
            sorted({int(w) for w in wide_bs1_widths if int(w) > self.block_size}, reverse=True)
        )
        self.hidden_width = int(hidden_width)
        self.hidden_dtype = hidden_dtype
        self.device = device
        self._append = append_fn
        self._batched_small_copy = batched_small_copy
        rows = max(self.max_bs * self.block_size, max(self.wide_bs1_widths, default=0))
        # Serving copies into these outside inference mode, so avoid inference tensors.
        self.hidden = torch.zeros(
            (rows, self.hidden_width), dtype=hidden_dtype, device=device
        )
        self.cache_loc = torch.zeros((rows,), dtype=torch.int64, device=device)
        self.positions = torch.zeros((rows,), dtype=torch.int64, device=device)
        self.commit_lens = torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._pool = None

    def _run(self, bs: int, width: int) -> None:
        rows = bs * width
        cache_loc = self.cache_loc[:rows]
        self._append(
            self.hidden[:rows],
            cache_loc,
            self.positions[:rows],
            cache_loc.view(bs, width),
            self.commit_lens[:bs],
        )

    def capture(self) -> None:
        # Private pool so graphs may replay on a side stream beside other graphs.
        self._pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        # Capture wide bs=1 widths first so largest allocations seed the shared pool.
        for width in self.wide_bs1_widths:
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self._run(1, width)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool, stream=stream):
                self._run(1, width)
            current.wait_stream(stream)
            self.graphs[(width, 1)] = graph
        # Largest width & batch first so smaller buckets share the pool allocations.
        for width in self.capture_widths:
            for bs in reversed(self.capture_bs):
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    self._run(bs, width)
                current.wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._pool, stream=stream):
                    self._run(bs, width)
                current.wait_stream(stream)
                self.graphs[(width, bs)] = graph

    def can_run_graph(self, bs: int, target_hidden: torch.Tensor) -> bool:
        if not (0 < bs <= self.max_bs and target_hidden.dtype == self.hidden_dtype):
            return False
        if target_hidden.ndim != 2 or target_hidden.shape[1] != self.hidden_width:
            return False
        rows = int(target_hidden.shape[0])
        if rows % bs != 0:
            return False
        width = rows // bs
        if width > self.block_size:
            return bs == 1 and (width, 1) in self.graphs
        return (width, self.bucket_for(bs)) in self.graphs

    def bucket_for(self, bs: int) -> int:
        return self.capture_bs[bisect.bisect_left(self.capture_bs, bs)]

    def load_batch(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> torch.cuda.CUDAGraph:
        """Copy live batch tensors into static buffers and return the graph."""
        bs = int(commit_lens.shape[0])
        rows = int(target_hidden.shape[0])
        width = rows // bs
        bucket = 1 if width > self.block_size else self.bucket_for(bs)
        small_dsts = [
            self.cache_loc[:rows],
            self.positions[:rows],
            self.commit_lens[:bs],
        ]
        small_srcs = [cache_loc, positions, commit_lens]
        self.hidden[:rows].copy_(target_hidden)
        if not (self._batched_small_copy and try_small_copy(small_dsts, small_srcs)):
            for dst, src in zip(small_dsts, small_srcs):
                dst.copy_(src)
        if bs < bucket:
            # Padding rows have commit_lens=0 so store_prefix writes nothing for them.
            self.commit_lens[bs:bucket].zero_()
        return self.graphs[(width, bucket)]
