"""Offline tests for orchestration, benchmarking, profiling analysis, reporting and the CLI.

SLURM tests use a fake command runner: they verify command construction and output parsing, NOT real
cluster execution (that evidence lives in benchmarks/results/ from Amarel jobs).
"""

import json
import subprocess
import sys

import pytest

from scalefront.benchmark import aggregate, load_suite, run_suite, variant_command
from scalefront.cli import main
from scalefront.comm import bus_bandwidth
from scalefront.profiling import overlap_stats
from scalefront.report import build_report
from scalefront.slurm import JobSpec, SlurmClient, render_sbatch
from tests.conftest import REPO


def test_render_multinode_sbatch():
    s = render_sbatch(
        JobSpec(
            name="mn",
            nodes=2,
            gpus_per_node=4,
            account="acct",
            partition="gpu",
            exclusive=True,
            args=["train", "-c", "x.yaml"],
            env={"NCCL_DEBUG": "INFO"},
        )
    )
    assert "#SBATCH --nodes=2" in s and "#SBATCH --gres=gpu:4" in s and "#SBATCH --exclusive" in s
    assert "#SBATCH --ntasks-per-node=1" in s  # exactly one torchrun per node
    assert '--nnodes="$SLURM_NNODES" --nproc_per_node=4' in s
    assert "--rdzv_backend=c10d" in s and "-m scalefront train -c x.yaml" in s
    assert "export NCCL_DEBUG=INFO" in s and "qos" not in s  # unset fields omitted, never guessed


def test_render_array():
    s = render_sbatch(JobSpec(array="0-3%2"))
    assert "#SBATCH --array=0-3%2" in s and "%x-%A_%a.out" in s


class FakeRunner:
    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        out = self.responses.get(cmd[0], "")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


def test_slurm_client_submit_status_diagnose(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeRunner({"sbatch": "12345;cluster\n", "sacct": "12345|sf|FAILED|1:0|00:03:10|gpu005\n"})
    c = SlurmClient(tmp_path / "jobs.jsonl", runner=fake)
    jid = c.submit(JobSpec(name="sf", log_dir=str(tmp_path / "logs")))
    assert jid == "12345" and fake.calls[0][:2] == ["sbatch", "--parsable"]
    assert c.status("12345")["state"] == "FAILED"
    (tmp_path / "logs" / "sf-12345.out").write_text("...\ntorch.OutOfMemoryError: CUDA out of memory\n")
    d = c.diagnose("12345")
    assert any("out of memory" in f for f in d["findings"]) and "OutOfMemoryError" in d["last_error_line"]
    assert [j["job_id"] for j in c.jobs()] == ["12345"]


def test_job_yaml_rejects_unknown(tmp_path):
    p = tmp_path / "j.yaml"
    p.write_text("name: x\ngpus: 2\n")
    with pytest.raises(ValueError, match="unknown"):
        JobSpec.from_yaml(p)


def test_bus_bandwidth_conventions():
    algbw, busbw = bus_bandwidth("all_reduce", 1_000_000, 0.001, 4)
    assert algbw == pytest.approx(1e9) and busbw == pytest.approx(1.5e9)
    assert bus_bandwidth("all_gather", 1_000_000, 0.001, 4)[1] == pytest.approx(0.75e9)


def test_overlap_from_trace():
    ev = [
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 0, "dur": 100},
        {"ph": "X", "cat": "kernel", "name": "sm80_gemm", "ts": 50, "dur": 100},
        {"ph": "X", "cat": "kernel", "name": "sm80_gemm", "ts": 60, "dur": 20},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 0, "dur": 999},
    ]
    s = overlap_stats(ev)
    assert s["comm_kernel_ms"] == pytest.approx(0.1) and s["compute_kernel_ms"] == pytest.approx(0.1)
    assert s["overlap_fraction"] == pytest.approx(0.5) and s["exposed_comm_ms"] == pytest.approx(0.05)
    assert s["per_collective"]["AllReduce"]["overlap_fraction"] == pytest.approx(0.5)


def _suite(tmp_path):
    p = tmp_path / "suite.yaml"
    p.write_text(f"""name: mini
base: {(REPO / "configs/training/cpu_smoke.yaml").as_posix()}
repeats: 2
set: [max_steps=6, log_interval=2, eval_interval=6, warmup_steps=1, "checkpoint.dir=null",
      checkpoint.interval=0]
variants:
  - {{name: base, set: []}}
  - {{name: accum2, set: [grad_accum_steps=2, micro_batch_size=2]}}
  - {{name: broken, set: [model.n_heads=3]}}
""")
    return p


def test_benchmark_suite_end_to_end(tmp_path):
    res = run_suite(_suite(tmp_path), tmp_path / "results", timeout=300)
    v = res["variants"]
    assert v["base"]["n_ok"] == 2 and v["accum2"]["n_ok"] == 2
    assert v["broken"]["n_ok"] == 0 and v["broken"]["statuses"] == [
        "failed",
        "failed",
    ]  # recorded, not dropped
    assert v["base"]["tokens_per_s"]["n"] == 2
    again = aggregate(tmp_path / "results" / "mini", load_suite(_suite(tmp_path)))  # from raw files only
    assert again["variants"]["base"]["tokens_per_s"] == v["base"]["tokens_per_s"]
    page = build_report(tmp_path / "results", tmp_path / "report")
    text = page.read_text()
    assert (
        "mini" in text
        and "mini_throughput.png" in text
        and (tmp_path / "report" / "mini_throughput.png").exists()
    )
    md = (tmp_path / "report" / "results.md").read_text()
    assert "## mini" in md and "| broken | 1 | 0/2 | failed,failed |" in md


def test_report_recovery_table(tmp_path):
    rec = tmp_path / "results" / "recovery"
    rec.mkdir(parents=True)
    d = {"strategy": "fsdp", "nproc": 4, "checkpoint_bytes": 3 * 2**30, "checkpoint_write_s": [3.0, 1.0, 2.0]}
    d |= {"checkpoint_read_s": 1.5, "lost_steps": 20, "max_abs_weight_diff": 0.0, "bitwise_identical": True}
    d |= {"auto_restart_ok": True, "auto_restart_overhead_s": 42.0}
    (rec / "fsdp_medium_4gpu.json").write_text(json.dumps(d))
    build_report(tmp_path / "results", tmp_path / "rep")
    md = (tmp_path / "rep" / "results.md").read_text()
    assert "| fsdp | 4 | 3,072 | 2.00 | 1.50 | 20 | 0.00e+00 | - | True | True | 42.0 |" in md


def test_variant_command_uses_torchrun_for_multiproc(tmp_path):
    suite = {"base": "b.yaml", "set": [], "variants": []}
    single = variant_command(suite, {"name": "a"}, tmp_path, 0)
    multi = variant_command(suite, {"name": "b", "nproc": 2, "set": ["strategy=ddp"]}, tmp_path, 0)
    assert single[1:3] == ["-m", "scalefront"] and "torch.distributed.run" in multi
    assert "--nproc_per_node=2" in multi


def test_report_pending_state(tmp_path):
    text = build_report(tmp_path / "none", tmp_path / "rep").read_text()
    assert "Pending hardware validation" in text and "<img" not in text


def test_cli_train_doctor_and_config_error(tmp_path, capsys):
    assert main(["doctor", "--json"]) in (0, 1)
    assert json.loads(capsys.readouterr().out)["gloo_available"] is True
    assert (
        main(
            [
                "train",
                "-c",
                str(REPO / "configs/training/cpu_smoke.yaml"),
                "-s",
                f"out_dir={tmp_path}",
                "-s",
                "max_steps=6",
                "-s",
                "log_interval=2",
                "-s",
                "checkpoint.dir=null",
                "-s",
                "checkpoint.interval=0",
            ]
        )
        == 0
    )
    assert main(["train", "-c", str(REPO / "configs/training/cpu_smoke.yaml"), "-s", "model.n_heads=3"]) == 2


def test_cli_entrypoint_subprocess():
    r = subprocess.run([sys.executable, "-m", "scalefront", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "benchmark" in r.stdout
