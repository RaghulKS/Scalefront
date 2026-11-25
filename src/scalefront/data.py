"""Data pipeline: datasets, resumable distributed sampling, DataLoader tuning, CUDA-stream prefetch.

Sharding invariant: each epoch draws one global permutation (seeded by seed+epoch), truncated to a
multiple of world_size. Rank r reads perm[start + r :: world]. Global micro-step j therefore consumes
the contiguous slice perm[start + j*W*B : start + (j+1)*W*B] regardless of world size W, which gives:
  * no sample duplicated across ranks (no padding; the <W-sample tail is dropped, like drop_last),
  * single-process training with batch W*B sees exactly the same samples per step as W ranks,
  * resume is exact by storing the global number of samples consumed in the epoch.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from scalefront.config import TrainConfig
from scalefront.metrics import PhaseTimer


class SyntheticTokens(Dataset):
    """Deterministic learnable sequences x[t+1] = (x[t] + stride) mod V, generated per index.

    For infrastructure tests and controlled benchmarks ONLY - not evidence of language-model quality.
    """

    def __init__(self, n_samples: int, seq_len: int, vocab_size: int, seed: int):
        self.n, self.L, self.V, self.seed = n_samples, seq_len, vocab_size, seed

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        rng = np.random.Generator(np.random.PCG64([self.seed, i]))
        start, stride = rng.integers(0, self.V), rng.integers(1, 17)
        seq = (start + stride * np.arange(self.L + 1)) % self.V
        return torch.from_numpy(seq.astype(np.int64))


class TokenBlocks(Dataset):
    """Fixed-length non-overlapping blocks of L+1 tokens from a flat uint16 token file (memmap)."""

    def __init__(self, path: str | Path, seq_len: int):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.L = seq_len
        self.n = (len(self.tokens) - 1) // seq_len
        if self.n <= 0:
            raise ValueError(f"{path}: too few tokens for seq_len={seq_len}")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        s = i * self.L
        return torch.from_numpy(self.tokens[s : s + self.L + 1].astype(np.int64))


class ResumableDistributedSampler(Sampler[int]):
    def __init__(self, n: int, rank: int, world: int, seed: int, shuffle: bool = True):
        if n < world:
            raise ValueError(f"dataset of {n} samples cannot be sharded over {world} ranks")
        self.n, self.rank, self.world, self.seed, self.shuffle = n, rank, world, seed, shuffle
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        # Align to the current world size: after a world-size change the saved position may not be a
        # multiple of W, which would give ranks unequal lengths (and divergent epoch rollovers).
        self.epoch, self.start = epoch, start - start % self.world

    def global_order(self) -> list[int]:
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            perm = torch.randperm(self.n, generator=g).tolist()
        else:
            perm = list(range(self.n))
        return perm[: self.n - self.n % self.world]

    def __iter__(self) -> Iterator[int]:
        return iter(self.global_order()[self.start + self.rank :: self.world])

    def __len__(self) -> int:
        return (self.n - self.n % self.world - self.start) // self.world


def build_datasets(cfg: TrainConfig) -> tuple[Dataset, Dataset]:
    m, d = cfg.model, cfg.data
    if d.kind == "synthetic":
        return (
            SyntheticTokens(d.synthetic_train_samples, m.seq_len, m.vocab_size, cfg.seed),
            SyntheticTokens(d.synthetic_val_samples, m.seq_len, m.vocab_size, cfg.seed + 1_000_003),
        )
    root = Path(d.path or "")
    return TokenBlocks(root / "train.bin", m.seq_len), TokenBlocks(root / "val.bin", m.seq_len)


def make_loader(ds: Dataset, sampler: Sampler, cfg: TrainConfig, drop_last: bool = True) -> DataLoader:
    d = cfg.data
    kw: dict[str, Any] = {}
    if d.num_workers > 0:
        kw = dict(persistent_workers=d.persistent_workers, prefetch_factor=d.prefetch_factor)
    return DataLoader(
        ds,
        batch_size=cfg.micro_batch_size,
        sampler=sampler,
        drop_last=drop_last,
        num_workers=d.num_workers,
        pin_memory=d.pin_memory,
        **kw,
    )


class TrainStream:
    """Infinite iterator over training micro-batches that tracks a resumable global position.

    Yields (inputs, targets) already on `device`. With cuda_prefetch, batch N+1's H2D copy is issued
    on a side stream while batch N computes; position counts only batches *delivered* to the trainer,
    so a prefetched-but-unused batch is simply regenerated after resume.
    """

    def __init__(self, ds: Dataset, cfg: TrainConfig, rank: int, world: int, device: torch.device):
        self.cfg, self.world, self.device = cfg, world, device
        self.sampler = ResumableDistributedSampler(len(ds), rank, world, cfg.seed, cfg.data.shuffle)  # type: ignore[arg-type]
        self.loader = make_loader(ds, self.sampler, cfg)
        if len(self.loader) == 0:
            raise ValueError("dataset too small for one global micro-batch")
        self.epoch, self.consumed = 0, 0  # consumed = global samples delivered this epoch
        self.non_blocking = cfg.data.non_blocking and device.type == "cuda"
        self.stream = torch.cuda.Stream(device) if cfg.data.cuda_prefetch else None
        self._it: Iterator | None = None
        self._next: tuple[tuple[torch.Tensor, torch.Tensor], tuple[int, int]] | None = None
        self._fpos = (0, 0)
        self.timer = PhaseTimer(device, enabled=False)  # trainer swaps in its timer

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "consumed": self.consumed}

    def load_state_dict(self, s: dict[str, int]) -> None:
        step = self.cfg.micro_batch_size * self.world  # round down to a whole global micro-batch
        self.epoch, self.consumed = s["epoch"], s["consumed"] - s["consumed"] % step
        self._it, self._next = None, None

    def _host_batch(self) -> tuple[torch.Tensor, tuple[int, int]]:
        """Next host batch tagged with the stream position *after* it (fetch side may run ahead)."""
        if self._it is None:
            self._fpos = (self.epoch, self.consumed)
            self.sampler.set_epoch(*self._fpos)
            self._it = iter(self.loader)
        try:
            b = next(self._it)
        except StopIteration:
            self._fpos = (self._fpos[0] + 1, 0)
            self.sampler.set_epoch(*self._fpos)
            self._it = iter(self.loader)
            b = next(self._it)
        self._fpos = (self._fpos[0], self._fpos[1] + self.cfg.micro_batch_size * self.world)
        return b, self._fpos

    def _to_device(self, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = b.to(self.device, non_blocking=self.non_blocking)
        return b[:, :-1], b[:, 1:]

    def _prefetch(self) -> None:
        host, pos = self._host_batch()
        assert self.stream is not None
        with torch.cuda.stream(self.stream):
            self._next = (self._to_device(host), pos)

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        t0 = time.perf_counter()
        if self.stream is None:
            host, pos = self._host_batch()
            self.timer.add_host("data_wait_host", time.perf_counter() - t0)
            with self.timer.phase("h2d"):
                out = self._to_device(host)
        else:  # H2D runs on the side stream (overlapped); host fetch of batch N+1 is still timed
            if self._next is None:
                self._prefetch()
            assert self._next is not None
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            out, pos = self._next
            for t in out:
                t.record_stream(torch.cuda.current_stream(self.device))  # keep memory alive for compute
            self._prefetch()
            self.timer.add_host("data_wait_host", time.perf_counter() - t0)
        self.epoch, self.consumed = pos
        return out

    def __iter__(self) -> TrainStream:
        return self


def eval_batches(ds: Dataset, cfg: TrainConfig, rank: int, world: int) -> DataLoader:
    """The first eval_batches x micro_batch_size validation sequences, strided over ranks.

    The set is fixed by the config, not by the world size, so validation loss is comparable between runs
    on different GPU counts (rounded down to a multiple of world so every rank runs the same number of
    forwards, which FSDP's collectives require).
    """
    n = min(len(ds), max(world, cfg.eval_batches * cfg.micro_batch_size))  # type: ignore[arg-type]
    sampler = ResumableDistributedSampler(n, rank, world, cfg.seed, shuffle=False)
    return make_loader(ds, sampler, cfg, drop_last=False)


# ---------------------------------------------------------------- dataset preparation

DATASETS = {
    # Public-domain Shakespeare compilation from karpathy/char-rnn (MIT repo). ~1 MB: demos / CI only.
    "tinyshakespeare": {
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "license": "public domain text (works of Shakespeare)",
    },
    # TinyStories (Eldan & Li, 2023), GPT-4 generated stories. CDLA-Sharing-1.0.
    "tinystories": {
        "train_url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        "val_url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
        "license": "CDLA-Sharing-1.0",
    },
}


def _download(url: str, dest: Path) -> Path:
    import urllib.request

    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 (fixed https URLs above)
        tmp.replace(dest)
    return dest


def _encode_docs(docs, enc, out: Path, max_tokens: int) -> int:
    """GPT-2 BPE, EOT token appended after every document, written as flat uint16."""
    n = 0
    with open(out, "wb") as f:
        batch: list[str] = []

        def flush() -> int:
            ids = [t for doc in enc.encode_ordinary_batch(batch) for t in (*doc, enc.eot_token)]
            arr = np.asarray(ids[: max(0, max_tokens - n)] if max_tokens else ids, dtype=np.uint16)
            arr.tofile(f)
            return len(arr)

        for doc in docs:
            batch.append(doc)
            if len(batch) == 1024:
                n += flush()
                batch = []
                if max_tokens and n >= max_tokens:
                    return n
        if batch:
            n += flush()
    return n


def _split_stories(path: Path):
    buf: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "<|endoftext|>" in line:
                doc = "".join(buf).strip()
                if doc:
                    yield doc
                buf = []
            else:
                buf.append(line)
    if "".join(buf).strip():
        yield "".join(buf).strip()


def prepare_dataset(name: str, out_dir: str | Path, max_train_tokens: int = 0) -> dict:
    import json

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    out = Path(out_dir)
    raw = out / "raw"
    if name == "tinyshakespeare":
        text = _download(DATASETS[name]["url"], raw / "input.txt").read_text(encoding="utf-8")
        cut = int(len(text) * 0.9)  # deterministic contiguous split: first 90% train, last 10% val
        n_train = _encode_docs([text[:cut]], enc, out / "train.bin", max_train_tokens)
        n_val = _encode_docs([text[cut:]], enc, out / "val.bin", 0)
    elif name == "tinystories":
        tr = _download(DATASETS[name]["train_url"], raw / "train.txt")
        va = _download(DATASETS[name]["val_url"], raw / "valid.txt")  # official validation split
        n_train = _encode_docs(_split_stories(tr), enc, out / "train.bin", max_train_tokens)
        n_val = _encode_docs(_split_stories(va), enc, out / "val.bin", 0)
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASETS)}")
    meta = {
        "dataset": name,
        "tokenizer": "tiktoken gpt2",
        "eot_token": enc.eot_token,
        "dtype": "uint16",
        "train_tokens": n_train,
        "val_tokens": n_val,
        "license": DATASETS[name]["license"],
        "source": {k: v for k, v in DATASETS[name].items() if k.endswith("url")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta
