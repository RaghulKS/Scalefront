# Scalefront: working notes for Claude Code

Distributed Transformer training infrastructure (PyTorch DDP / FSDP2 / DCP, NCCL, SLURM).
Read `docs/progress.md` first: it is the source of truth for status, validation level, and next actions.

## Layout
- `src/scalefront/`: `config.py` (dataclass configs + validation), `model.py`, `data.py` (sampler/stream/prefetch),
  `distributed.py` (PG lifecycle, DDP/FSDP2 wrap), `train.py` (Trainer), `checkpoint.py` (DCP + manifest),
  `metrics.py` (timers, MFU, scaling math), `slurm.py`, `benchmark.py`, `comm.py`, `profiling.py`, `report.py`, `cli.py`
- `tests/`: unit + single-process integration run anywhere; `test_distributed.py` needs Linux (torchrun/gloo);
  `test_gpu.py` needs CUDA (run on Amarel).
- `configs/`, `scripts/slurm/`, `benchmarks/results/` (raw evidence, committed), `docs/`.

## Commands
- Windows dev venv: `.venv/Scripts/python -m pytest -q` (distributed tests auto-skip on Windows).
- Linux/WSL: `python -m pytest -q` (includes torchrun gloo tests). `GLOO_SOCKET_IFNAME=lo` is set by tests.
- Lint/type: `ruff check src tests && mypy`.

## Rules
- Never fabricate results. Hardware claims must link to raw files under `benchmarks/results/`.
- Real commit timestamps only.
- Never run GPU work on Amarel login nodes; use sbatch. Amarel runs live in `/scratch/$USER/scalefront`.
- Capability status vocabulary: hardware-validated / CPU-validated / implemented-pending / blocked / not implemented.
