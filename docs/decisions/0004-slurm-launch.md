# ADR 0004: One torchrun per node under srun

**Status:** accepted

**Decision.** sbatch requests `--ntasks-per-node=1`; `srun` starts one `torchrun` per node, which spawns
`gpus_per_node` workers and rendezvouses via c10d on the first node (`MASTER_ADDR` from
`scontrol show hostnames`, job-unique port). Cluster-specific values (account, partition, constraint)
are passed on the command line or in job YAML, never hardcoded in templates.

**Rejected:** `srun --ntasks-per-node=<gpus>` with SLURM-derived ranks. It works, but it duplicates
torchrun's restart and rendezvous logic. Mixing it with torchrun creates gpus x gpus workers.
