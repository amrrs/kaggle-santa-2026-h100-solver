#!/usr/bin/env python3
"""Nebius H100 launcher for the GOLD-V10 production sweep (310-minute hard fuse, checkpoints every 5 puzzles)."""
import json, os, subprocess, sys, time
from pathlib import Path

# Cloud and Kaggle credentials stay in the environment. Never commit them.
PARENT_ID = os.environ["NEBIUS_PROJECT_ID"]
SUBNET_ID = os.environ["NEBIUS_SUBNET_ID"]
KAGGLE_USER = os.environ["KAGGLE_USERNAME"]
KAGGLE_KEY = os.environ["KAGGLE_KEY"]

def run(cmd, check=True):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"CMD FAILED ({r.returncode}): {' '.join(cmd)}\nSTDERR: {r.stderr}\nSTDOUT: {r.stdout}")
    return r

def main():
    chunk_tag = sys.argv[1] if len(sys.argv) > 1 else "chunk1"
    pids_name = f"{chunk_tag}_pids.txt"
    thr = sys.argv[2] if len(sys.argv) > 2 else "16"

    kaggle_json = json.dumps({"username": KAGGLE_USER, "key": KAGGLE_KEY})
    write_files = [("/root/.kaggle/kaggle.json", "0600", kaggle_json)]

    run_sh = f"""#!/bin/bash
set -uo pipefail
(sleep 18600; echo "[HARD_TIMEOUT_310M] forcing poweroff"; poweroff -f) &
trap 'echo "[$(date -u +%H:%M:%S)] EXIT_CODE=$? — shutting down in 5s"; sleep 5; poweroff -f || shutdown -h now || true' EXIT
export HOME=/root
export KAGGLE_CONFIG_DIR=/root/.kaggle
export PATH="/usr/local/cuda/bin:/usr/local/bin:/root/.local/bin:$PATH"
mkdir -p /opt/gold_v10_sweep /opt/gold_v10_sweep_out /root/.kaggle
chmod 600 /root/.kaggle/* || true
echo "[$(date -u +%H:%M:%S)] === GOLD-V10 PRODUCTION SWEEP BOOT ({chunk_tag}) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if ! command -v g++ >/dev/null 2>&1 || ! command -v pip3 >/dev/null 2>&1 || ! command -v unzip >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 update -qq
  DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y -qq g++ python3-pip unzip
fi
if ! command -v kaggle >/dev/null 2>&1; then
  python3 -m pip install --break-system-packages -q kaggle 2>&1 | tail -n 10
fi
KBIN=$(command -v kaggle || echo /usr/local/bin/kaggle)
cat <<'META' > /opt/gold_v10_sweep_out/dataset-metadata.json
{{"title": "s26-gold-v10-sweep-out", "id": "{KAGGLE_USER}/s26-gold-v10-sweep-out", "licenses": [{{"name": "CC0-1.0"}}]}}
META
# Pull any prior sweep wins so chunk2 appends cleanly to chunk1!
$KBIN datasets download -d {KAGGLE_USER}/s26-gold-v10-sweep-out -p /opt/gold_v10_sweep_out --unzip || true
cd /opt/gold_v10_sweep
$KBIN datasets download -d {KAGGLE_USER}/s26-gold-v10-sweep -p /opt/gold_v10_sweep --unzip
ls -lh /opt/gold_v10_sweep
timeout 18000 python3 -u /opt/gold_v10_sweep/run_v10_sweep.py /opt/gold_v10_sweep/puzzles.csv /opt/gold_v10_sweep/{pids_name} "{chunk_tag}" "{thr}" /opt/gold_v10_sweep_out 2>&1 | tee /opt/gold_v10_sweep_out/{chunk_tag}.log
echo "[$(date -u +%H:%M:%S)] pipeline_rc=${{PIPESTATUS[0]}}"
$KBIN datasets version -p /opt/gold_v10_sweep_out -m "GOLD-V10 {chunk_tag} FINAL $(date -u +%H%M%S)" --dir-mode zip || $KBIN datasets create -p /opt/gold_v10_sweep_out --dir-mode zip || true
echo "[$(date -u +%H:%M:%S)] === GOLD_V10_SWEEP_{chunk_tag.upper()}_DONE ==="
"""
    write_files.append(("/opt/gold_v10_sweep/run.sh", "0755", run_sh))

    lines = ["#cloud-config", "write_files:"]
    for path, perm, content in write_files:
        lines.append(f"  - path: {path}")
        lines.append(f"    permissions: '{perm}'")
        lines.append("    content: |")
        for cl in content.splitlines():
            lines.append("      " + cl)
    lines.append("runcmd:")
    lines.append("  - bash /opt/gold_v10_sweep/run.sh > /dev/ttyS0 2>&1")
    cloud_init = "\n".join(lines) + "\n"
    print(f"cloud-init size: {len(cloud_init)} chars", flush=True)
    assert len(cloud_init) <= 32000

    ts = time.strftime("%m%d-%H%M%S")
    disk_name = f"gold-v10-{chunk_tag}-disk-{ts}"
    vm_name   = f"gold-v10-{chunk_tag}-vm-{ts}"
    disk_spec = {
        "metadata": {"parent_id": PARENT_ID, "name": disk_name},
        "spec": {
            "size_gibibytes": 80,
            "type": "NETWORK_SSD",
            "source_image_family": {"image_family": "ubuntu24.04-cuda12"},
        },
    }
    Path("/tmp/v10_sweep_disk.json").write_text(json.dumps(disk_spec))
    d_out = json.loads(run(["nebius", "compute", "disk", "create", "--file", "/tmp/v10_sweep_disk.json", "--format", "json"]).stdout)
    disk_id = d_out["metadata"]["id"]
    print(f"Boot disk created: {disk_id}", flush=True)

    vm_id = None
    chosen = None
    attempts = [
        ("gpu-h100-sxm", "1gpu-16vcpu-200gb", True),
        ("gpu-h100-sxm", "1gpu-16vcpu-200gb", False),
    ]
    for plat, preset, is_preempt in attempts:
        vm_spec = {
            "metadata": {"parent_id": PARENT_ID, "name": vm_name},
            "spec": {
                "resources": {"platform": plat, "preset": preset},
                "boot_disk": {"attach_mode": "READ_WRITE", "existing_disk": {"id": disk_id}},
                "network_interfaces": [{"name": "eth0", "subnet_id": SUBNET_ID, "ip_address": {}, "public_ip_address": {}}],
                "cloud_init_user_data": cloud_init,
                "recovery_policy": "FAIL",
            },
        }
        if is_preempt:
            vm_spec["spec"]["preemptible"] = {"on_preemption": "STOP", "priority": 1}
            vm_spec["spec"]["follows_spot_price"] = {}
        Path("/tmp/v10_sweep_vm.json").write_text(json.dumps(vm_spec))
        tag = f"{plat}/{preset}" + (" (preemptible)" if is_preempt else "")
        print(f"Trying {tag}...", flush=True)
        r = run(["nebius", "compute", "instance", "create", "--file", "/tmp/v10_sweep_vm.json", "--format", "json"], check=False)
        if r.returncode == 0:
            vm_id = json.loads(r.stdout)["metadata"]["id"]
            chosen = tag
            break
        print(f"  {tag} failed: {r.stderr.strip()[:200]}", flush=True)

    if not vm_id:
        run(["nebius", "compute", "disk", "delete", "--id", disk_id], check=False)
        sys.exit(1)

    state = {"vm_id": vm_id, "disk_id": disk_id, "name": vm_name, "platform": chosen, "chunk": chunk_tag}
    Path(f"/tmp/v10_sweep_{chunk_tag}.json").write_text(json.dumps(state, indent=2))
    print(f"LAUNCHED! VM={vm_id} ({chosen}) | Disk={disk_id}", flush=True)

if __name__ == "__main__":
    main()
