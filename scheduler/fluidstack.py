"""
FluidStack SLURM Integration

Manages GPU jobs on FluidStack's SLURM cluster via SSH.
Falls back to simulation mode when SSH credentials are not set.

FluidStack provides SLURM access — jobs are submitted with sbatch,
monitored with squeue, and cancelled with scancel.
"""

import subprocess
import os
from datetime import datetime
from typing import Optional, List
from dataclasses import dataclass, field


@dataclass
class JobState:
    """Track the state of a SLURM job."""
    job_id: str
    job_name: str
    gpu_type: str
    gpu_count: int
    status: str = "PENDING"  # PENDING, RUNNING, STOPPED, COMPLETED
    partition: str = ""
    node: str = ""
    started_at: Optional[datetime] = None
    stopped_at: Optional[datetime] = None
    total_run_hours: float = 0.0
    hourly_cost: float = 2.45


class FluidStackController:
    """
    Manages GPU workloads on FluidStack's SLURM cluster.
    Uses SSH + SLURM commands when credentials are set, simulates otherwise.
    """

    def __init__(self, simulate: Optional[bool] = None):
        self.ssh_host = os.environ.get("FLUIDSTACK_SSH_HOST", "")
        self.ssh_user = os.environ.get("FLUIDSTACK_SSH_USER", "")
        self.ssh_key = os.environ.get("FLUIDSTACK_SSH_KEY_PATH", "~/.ssh/id_rsa")
        self.ssh_port = os.environ.get("FLUIDSTACK_SSH_PORT", "22")
        self.partition = os.environ.get("FLUIDSTACK_SLURM_PARTITION", "")
        self.account = os.environ.get("FLUIDSTACK_SLURM_ACCOUNT", "")

        if simulate is not None:
            self.simulate = simulate
        else:
            self.simulate = not bool(self.ssh_host and self.ssh_user)

        self.jobs: dict = {}
        self.event_log: List[dict] = []

        if self.simulate:
            self._init_simulated()
            self._log("INIT", "system", "Running in SIMULATION mode (set FLUIDSTACK_SSH_HOST for real SLURM)")
        else:
            self._log("INIT", "system", f"Connected to SLURM cluster at {self.ssh_host}")

    def _init_simulated(self):
        """Create simulated job pool."""
        self.jobs = {
            "sim-001": JobState(
                job_id="sim-001",
                job_name="training-run-1",
                gpu_type="H100_SXM5_80GB",
                gpu_count=8,
                status="STOPPED",
                partition="gpu",
                hourly_cost=2.45,
            ),
            "sim-002": JobState(
                job_id="sim-002",
                job_name="training-run-2",
                gpu_type="H100_SXM5_80GB",
                gpu_count=8,
                status="STOPPED",
                partition="gpu",
                hourly_cost=2.45,
            ),
        }

    def _ssh_cmd(self, command: str, timeout: int = 30) -> tuple:
        """Run a command on the SLURM login node via SSH."""
        cmd = [
            "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10",
            "-i", os.path.expanduser(self.ssh_key),
            "-p", self.ssh_port,
            f"{self.ssh_user}@{self.ssh_host}",
            command,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return result.returncode, result.stdout, result.stderr
        except subprocess.TimeoutExpired:
            return -1, "", "SSH command timed out"
        except Exception as e:
            return -1, "", str(e)

    @property
    def mode_label(self) -> str:
        return "SIMULATION" if self.simulate else "SLURM LIVE"

    # ============================================================
    # SLURM Job Lifecycle
    # ============================================================

    def submit_job(
        self,
        script_path: str,
        job_name: str = "power-to-prefill",
        gpu_type: str = "H100_SXM5_80GB",
        gpu_count: int = 1,
        time_limit: str = "24:00:00",
    ) -> dict:
        """Submit a training job via sbatch."""
        if self.simulate:
            jid = f"sim-{len(self.jobs)+1:03d}"
            self.jobs[jid] = JobState(
                job_id=jid,
                job_name=job_name,
                gpu_type=gpu_type,
                gpu_count=gpu_count,
                status="PENDING",
                partition=self.partition or "gpu",
                hourly_cost=2.45,
            )
            self._log("SUBMIT", jid, f"Simulated submit: {gpu_count}x {gpu_type}")
            return {"success": True, "job_id": jid, "status": "PENDING"}

        sbatch_args = [f"--job-name={job_name}"]
        sbatch_args.append(f"--gres=gpu:{gpu_count}")
        sbatch_args.append(f"--time={time_limit}")
        if self.partition:
            sbatch_args.append(f"--partition={self.partition}")
        if self.account:
            sbatch_args.append(f"--account={self.account}")

        cmd = f"sbatch {' '.join(sbatch_args)} {script_path}"
        try:
            rc, out, err = self._ssh_cmd(cmd)
            if rc == 0 and "Submitted batch job" in out:
                jid = out.strip().split()[-1]
                self._log("SUBMIT", jid, f"Submitted: {gpu_count}x {gpu_type}")
                return {"success": True, "job_id": jid, "status": "PENDING"}
            else:
                error = err.strip() or out.strip() or f"sbatch exit code {rc}"
                self._log("SUBMIT_FAIL", "", error)
                return {"success": False, "error": error}
        except Exception as e:
            self._log("SUBMIT_FAIL", "", str(e))
            return {"success": False, "error": str(e)}

    def start_instance(self, job_id: str) -> dict:
        """Release a held SLURM job (scontrol release) or resubmit."""
        now = datetime.now()

        if self.simulate:
            if job_id in self.jobs:
                job = self.jobs[job_id]
                job.status = "RUNNING"
                job.started_at = now
                self._log("START", job_id, f"Simulated start at {now.isoformat()}")
                return {"success": True, "job_id": job_id, "status": "RUNNING"}
            return {"success": False, "error": "Job not found"}

        rc, out, err = self._ssh_cmd(f"scontrol release {job_id}")
        if rc == 0:
            self._log("START", job_id, "Released hold on job")
            return {"success": True, "job_id": job_id, "status": "PENDING"}
        else:
            error = err.strip() or out.strip()
            self._log("START_FAIL", job_id, error)
            return {"success": False, "error": error}

    def stop_instance(self, job_id: str) -> dict:
        """Hold a SLURM job (scontrol hold) to pause without killing."""
        now = datetime.now()

        if self.simulate:
            if job_id in self.jobs:
                job = self.jobs[job_id]
                if job.started_at:
                    run_hours = (now - job.started_at).total_seconds() / 3600
                    job.total_run_hours += run_hours
                job.status = "STOPPED"
                job.stopped_at = now
                self._log("STOP", job_id, "Simulated stop")
                return {"success": True, "job_id": job_id, "status": "STOPPED"}
            return {"success": False, "error": "Job not found"}

        rc, out, err = self._ssh_cmd(f"scontrol hold {job_id}")
        if rc == 0:
            self._log("STOP", job_id, "Held job")
            return {"success": True, "job_id": job_id, "status": "HELD"}
        else:
            error = err.strip() or out.strip()
            self._log("STOP_FAIL", job_id, error)
            return {"success": False, "error": error}

    def cancel_job(self, job_id: str) -> dict:
        """Cancel a SLURM job (scancel)."""
        if self.simulate:
            if job_id in self.jobs:
                del self.jobs[job_id]
                self._log("CANCEL", job_id, "Simulated cancel")
                return {"success": True, "job_id": job_id}
            return {"success": False, "error": "Job not found"}

        rc, out, err = self._ssh_cmd(f"scancel {job_id}")
        if rc == 0:
            self._log("CANCEL", job_id, "Cancelled job")
            return {"success": True, "job_id": job_id}
        else:
            error = err.strip() or out.strip()
            self._log("CANCEL_FAIL", job_id, error)
            return {"success": False, "error": error}

    def list_instances(self) -> List[dict]:
        """List all SLURM jobs (squeue)."""
        if self.simulate:
            return [
                {
                    "id": job.job_id,
                    "job_name": job.job_name,
                    "gpu_type": job.gpu_type,
                    "gpu_count": job.gpu_count,
                    "status": job.status,
                    "partition": job.partition,
                    "node": job.node,
                    "hourly_cost": job.hourly_cost,
                    "total_run_hours": round(job.total_run_hours, 2),
                }
                for job in self.jobs.values()
            ]

        fmt = "%.18i %.50j %.10P %.8T %.6D %.4C %R"
        rc, out, err = self._ssh_cmd(f'squeue -u {self.ssh_user} -o "{fmt}" --noheader')
        if rc != 0:
            self._log("LIST_FAIL", "system", err.strip())
            return []

        jobs = []
        for line in out.strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 6:
                jobs.append({
                    "id": parts[0],
                    "job_name": parts[1],
                    "partition": parts[2],
                    "status": parts[3],
                    "nodes": parts[4],
                    "cpus": parts[5],
                    "nodelist": parts[6] if len(parts) > 6 else "",
                })
        self._log("LIST", "system", f"Listed {len(jobs)} jobs")
        return jobs

    def get_instance(self, job_id: str) -> Optional[dict]:
        """Get details for a single SLURM job."""
        if self.simulate:
            if job_id in self.jobs:
                job = self.jobs[job_id]
                return {
                    "id": job.job_id,
                    "job_name": job.job_name,
                    "gpu_type": job.gpu_type,
                    "gpu_count": job.gpu_count,
                    "status": job.status,
                    "partition": job.partition,
                    "node": job.node,
                }
            return None

        rc, out, err = self._ssh_cmd(f"scontrol show job {job_id}")
        if rc == 0 and out.strip():
            info = {}
            for token in out.split():
                if "=" in token:
                    k, v = token.split("=", 1)
                    info[k] = v
            return {
                "id": info.get("JobId", job_id),
                "job_name": info.get("JobName", ""),
                "status": info.get("JobState", "UNKNOWN"),
                "partition": info.get("Partition", ""),
                "node": info.get("NodeList", ""),
                "gres": info.get("Gres", ""),
            }
        return None

    def get_available_configs(self) -> List[dict]:
        """Get available GPU partitions/resources (sinfo)."""
        if self.simulate:
            return [
                {"partition": "gpu", "gpu_type": "H100_SXM5_80GB", "nodes": 4,
                 "gpus_per_node": 8, "price_per_gpu_hr": "2.30"},
                {"partition": "gpu-a100", "gpu_type": "A100_SXM4_80GB", "nodes": 8,
                 "gpus_per_node": 8, "price_per_gpu_hr": "1.55"},
            ]

        rc, out, err = self._ssh_cmd('sinfo -o "%P %G %D %a" --noheader')
        if rc != 0:
            return []

        configs = []
        for line in out.strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 4:
                configs.append({
                    "partition": parts[0],
                    "gres": parts[1],
                    "nodes": parts[2],
                    "available": parts[3],
                })
        return configs

    # ============================================================
    # Scheduler Integration
    # ============================================================

    def execute_schedule_action(self, action: str, electricity_price: float) -> dict:
        """Execute a scheduler decision across all jobs."""
        results = []

        if action == "start_all":
            if self.simulate:
                for jid, job in self.jobs.items():
                    if job.status == "STOPPED":
                        r = self.start_instance(jid)
                        results.append(r)
            else:
                for job in self.list_instances():
                    jid = job.get("id", "")
                    status = job.get("status", "")
                    if status in ("HELD", "STOPPED") and jid:
                        r = self.start_instance(jid)
                        results.append(r)
            return {
                "action": "start_all",
                "electricity_price": electricity_price,
                "results": results,
                "reason": f"Price ${electricity_price:.1f}/MWh below threshold",
            }

        elif action == "stop_all":
            if self.simulate:
                for jid, job in self.jobs.items():
                    if job.status == "RUNNING":
                        r = self.stop_instance(jid)
                        results.append(r)
            else:
                for job in self.list_instances():
                    jid = job.get("id", "")
                    status = job.get("status", "")
                    if status == "RUNNING" and jid:
                        r = self.stop_instance(jid)
                        results.append(r)
            return {
                "action": "stop_all",
                "electricity_price": electricity_price,
                "results": results,
                "reason": f"Price ${electricity_price:.1f}/MWh above threshold",
            }

        elif action == "status":
            return {
                "action": "status",
                "jobs": self.list_instances(),
                "electricity_price": electricity_price,
                "mode": self.mode_label,
            }

        return {"error": f"Unknown action: {action}"}

    # ============================================================
    # Event Log
    # ============================================================

    def _log(self, event_type: str, job_id: str, message: str):
        self.event_log.append({
            "timestamp": datetime.now().isoformat(),
            "event": event_type,
            "job_id": job_id,
            "message": message,
        })

    def get_event_log(self) -> List[dict]:
        return self.event_log


if __name__ == "__main__":
    print("=== FluidStack SLURM Controller ===\n")

    ctrl = FluidStackController()
    print(f"Mode: {ctrl.mode_label}\n")

    # List available configurations
    print("Available GPU configs:")
    for cfg in ctrl.get_available_configs():
        partition = cfg.get("partition", "?")
        gpu = cfg.get("gpu_type", cfg.get("gres", "?"))
        print(f"  {partition}: {gpu}")

    # List jobs
    print("\nJobs:")
    for job in ctrl.list_instances():
        jid = job.get("id", "?")
        status = job.get("status", "?")
        name = job.get("job_name", "?")
        print(f"  {jid}: {status} ({name})")

    # Test start/stop cycle
    print("\n--- Start all (price=$18/MWh) ---")
    r = ctrl.execute_schedule_action("start_all", 18.0)
    print(f"  {r['reason']}")

    print("\n--- Stop all (price=$65/MWh) ---")
    r = ctrl.execute_schedule_action("stop_all", 65.0)
    print(f"  {r['reason']}")

    print("\nEvent log:")
    for e in ctrl.get_event_log():
        print(f"  [{e['timestamp'][:19]}] {e['event']} {e['job_id']}: {e['message']}")
