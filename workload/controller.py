"""
Training Job Controller

Orchestrates the training workload on FluidStack GPU instances.
Connects to instances via SSH, deploys training script, manages lifecycle.

Usage:
    # Deploy and start training on a FluidStack instance
    python workload/controller.py deploy <instance_ip> --ssh_key ~/.ssh/id_rsa

    # Check training status
    python workload/controller.py status <instance_ip>

    # Stop training gracefully (saves checkpoint)
    python workload/controller.py stop <instance_ip>

    # Resume training from checkpoint
    python workload/controller.py resume <instance_ip>

    # Download checkpoints
    python workload/controller.py download <instance_ip> --local_dir ./checkpoints
"""

import os
import sys
import json
import argparse
import subprocess
import time
from pathlib import Path
from datetime import datetime

# Project files to upload to the instance
TRAINING_SCRIPT = Path(__file__).parent / "train.py"


def ssh_cmd(ip: str, command: str, ssh_key: str = "", user: str = "user",
            port: str = "22", timeout: int = 30) -> tuple:
    """Run a command on remote instance via SSH."""
    cmd = ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10"]
    if ssh_key:
        cmd += ["-i", ssh_key]
    if port != "22":
        cmd += ["-p", port]
    cmd += [f"{user}@{ip}", command]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "SSH command timed out"
    except Exception as e:
        return -1, "", str(e)


def scp_upload(ip: str, local_path: str, remote_path: str,
               ssh_key: str = "", user: str = "user", port: str = "22") -> bool:
    """Upload a file to remote instance via SCP."""
    cmd = ["scp", "-o", "StrictHostKeyChecking=no"]
    if ssh_key:
        cmd += ["-i", ssh_key]
    if port != "22":
        cmd += ["-P", port]
    cmd += [local_path, f"{user}@{ip}:{remote_path}"]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return result.returncode == 0
    except Exception as e:
        print(f"SCP error: {e}")
        return False


def scp_download(ip: str, remote_path: str, local_path: str,
                 ssh_key: str = "", user: str = "user", port: str = "22") -> bool:
    """Download files from remote instance via SCP."""
    cmd = ["scp", "-o", "StrictHostKeyChecking=no", "-r"]
    if ssh_key:
        cmd += ["-i", ssh_key]
    if port != "22":
        cmd += ["-P", port]
    cmd += [f"{user}@{ip}:{remote_path}", local_path]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return result.returncode == 0
    except Exception as e:
        print(f"SCP download error: {e}")
        return False


def deploy(ip: str, ssh_key: str = "", user: str = "user", port: str = "22",
           demo: bool = False):
    """Deploy training script and install dependencies on remote instance."""
    print(f"Deploying to {user}@{ip}:{port}...")

    # Test SSH connectivity
    rc, out, err = ssh_cmd(ip, "echo ok", ssh_key, user, port)
    if rc != 0:
        print(f"SSH connection failed: {err}")
        return False

    print("  SSH connection OK")

    # Create working directory
    ssh_cmd(ip, "mkdir -p ~/power-to-prefill/workload ~/power-to-prefill/checkpoints",
            ssh_key, user, port)

    # Upload training script
    print("  Uploading training script...")
    if not scp_upload(ip, str(TRAINING_SCRIPT), "~/power-to-prefill/workload/train.py",
                      ssh_key, user, port):
        print("  Failed to upload training script")
        return False

    # Install dependencies
    print("  Installing dependencies (this may take a few minutes)...")
    install_cmd = (
        "pip install torch transformers peft datasets accelerate "
        "--quiet 2>&1 | tail -3"
    )
    rc, out, err = ssh_cmd(ip, install_cmd, ssh_key, user, port, timeout=600)
    if rc != 0:
        print(f"  Dependency install may have issues: {err}")
    else:
        print("  Dependencies installed")

    # Start training in a tmux session
    print("  Starting training...")
    train_cmd = "cd ~/power-to-prefill && python workload/train.py"
    train_cmd += " --checkpoint_dir ./checkpoints"
    train_cmd += " --status_file ./training_status.json"
    if demo:
        train_cmd += " --demo"

    # Use tmux so training survives SSH disconnect
    tmux_cmd = f"tmux new-session -d -s training '{train_cmd}' 2>/dev/null || " \
               f"tmux send-keys -t training C-c; sleep 1; " \
               f"tmux kill-session -t training 2>/dev/null; " \
               f"tmux new-session -d -s training '{train_cmd}'"

    rc, out, err = ssh_cmd(ip, tmux_cmd, ssh_key, user, port)
    if rc != 0:
        # Fallback: use nohup
        nohup_cmd = f"cd ~/power-to-prefill && nohup {train_cmd} > training.log 2>&1 &"
        rc, out, err = ssh_cmd(ip, nohup_cmd, ssh_key, user, port)

    print("  Training started!")
    print(f"\n  Monitor: python workload/controller.py status {ip}")
    print(f"  Stop:    python workload/controller.py stop {ip}")
    return True


def check_status(ip: str, ssh_key: str = "", user: str = "user", port: str = "22"):
    """Check training status on remote instance."""
    rc, out, err = ssh_cmd(
        ip, "cat ~/power-to-prefill/training_status.json 2>/dev/null",
        ssh_key, user, port
    )
    if rc == 0 and out.strip():
        try:
            status = json.loads(out)
            print(f"Training Status:")
            print(f"  State:      {status.get('state', 'unknown')}")
            print(f"  Model:      {status.get('model', '?')}")
            print(f"  Step:       {status.get('current_step', '?')}/{status.get('total_steps', '?')}")
            print(f"  Epoch:      {status.get('current_epoch', '?')}")
            print(f"  Loss:       {status.get('loss', '?')}")
            print(f"  Last ckpt:  {status.get('last_checkpoint', 'none')}")
            print(f"  Updated:    {status.get('last_updated', '?')}")
            return status
        except json.JSONDecodeError:
            print(f"Invalid status file: {out[:200]}")
    else:
        # Check if process is running
        rc2, out2, _ = ssh_cmd(ip, "pgrep -f 'train.py' | head -1", ssh_key, user, port)
        if out2.strip():
            print(f"Training process running (PID: {out2.strip()}) but no status file yet")
        else:
            print("No training process found")
    return None


def stop_training(ip: str, ssh_key: str = "", user: str = "user", port: str = "22"):
    """Stop training gracefully (sends SIGTERM to save checkpoint)."""
    print(f"Sending SIGTERM to training process on {ip}...")

    # Find training PID
    rc, out, _ = ssh_cmd(ip, "pgrep -f 'workload/train.py'", ssh_key, user, port)
    if not out.strip():
        print("No training process found")
        return False

    pids = out.strip().split("\n")
    for pid in pids:
        pid = pid.strip()
        if pid:
            ssh_cmd(ip, f"kill -TERM {pid}", ssh_key, user, port)
            print(f"  Sent SIGTERM to PID {pid}")

    # Wait for checkpoint save
    print("  Waiting for checkpoint save...")
    for i in range(30):
        time.sleep(2)
        status = check_status(ip, ssh_key, user, port)
        if status and status.get("state") in ["stopped", "completed", "interrupted"]:
            print(f"\n  Training stopped cleanly. State: {status['state']}")
            if status.get("last_checkpoint"):
                print(f"  Last checkpoint: {status['last_checkpoint']}")
            return True

    print("  Timeout waiting for graceful shutdown")
    return False


def resume_training(ip: str, ssh_key: str = "", user: str = "user",
                    port: str = "22", demo: bool = False):
    """Resume training from latest checkpoint."""
    print(f"Resuming training on {ip}...")

    train_cmd = (
        "cd ~/power-to-prefill && python workload/train.py"
        " --checkpoint_dir ./checkpoints"
        " --status_file ./training_status.json"
        " --resume"
    )
    if demo:
        train_cmd += " --demo"

    tmux_cmd = (
        f"tmux kill-session -t training 2>/dev/null; "
        f"tmux new-session -d -s training '{train_cmd}'"
    )
    rc, out, err = ssh_cmd(ip, tmux_cmd, ssh_key, user, port)

    if rc != 0:
        nohup_cmd = f"nohup {train_cmd} > ~/power-to-prefill/training.log 2>&1 &"
        ssh_cmd(ip, nohup_cmd, ssh_key, user, port)

    print("  Training resumed from checkpoint!")
    return True


def download_checkpoints(ip: str, local_dir: str = "./checkpoints",
                         ssh_key: str = "", user: str = "user", port: str = "22"):
    """Download checkpoints from remote instance."""
    os.makedirs(local_dir, exist_ok=True)
    print(f"Downloading checkpoints from {ip} to {local_dir}...")

    success = scp_download(
        ip, "~/power-to-prefill/checkpoints/", local_dir,
        ssh_key, user, port
    )

    if success:
        print(f"  Checkpoints downloaded to {local_dir}")
    else:
        print("  Download failed")
    return success


def main():
    parser = argparse.ArgumentParser(description="Training job controller")
    parser.add_argument("action", choices=["deploy", "status", "stop", "resume", "download"],
                        help="Action to perform")
    parser.add_argument("ip", help="Instance IP address")
    parser.add_argument("--ssh_key", default="", help="Path to SSH private key")
    parser.add_argument("--user", default="user", help="SSH user (default: user)")
    parser.add_argument("--port", default="22", help="SSH port (default: 22)")
    parser.add_argument("--local_dir", default="./checkpoints",
                        help="Local directory for checkpoint download")
    parser.add_argument("--demo", action="store_true", help="Demo mode (fewer steps)")
    args = parser.parse_args()

    if args.action == "deploy":
        deploy(args.ip, args.ssh_key, args.user, args.port, args.demo)
    elif args.action == "status":
        check_status(args.ip, args.ssh_key, args.user, args.port)
    elif args.action == "stop":
        stop_training(args.ip, args.ssh_key, args.user, args.port)
    elif args.action == "resume":
        resume_training(args.ip, args.ssh_key, args.user, args.port, args.demo)
    elif args.action == "download":
        download_checkpoints(args.ip, args.local_dir, args.ssh_key, args.user, args.port)


if __name__ == "__main__":
    main()
