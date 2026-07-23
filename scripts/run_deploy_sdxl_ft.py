#!/usr/bin/env python3
"""Upload SDXL scripts to /speed-scratch via SFTP; submit jobs with sbatch only."""
import os
from pathlib import Path
import paramiko

PW = os.environ["SPEED_PASS"]
BASE = Path(__file__).resolve().parent
USER = os.environ.get("SPEED_USER", "b_shuvod")
REMOTE = f"/speed-scratch/{USER}/sdxl-ft"
SCRIPTS = f"{REMOTE}/scripts"

FILES = [
    "scratch_env.sh",
    "remote_pcb_prep.sh",
    "prepare_pcb100k.py",
    "remote_sdxl_train.sh",
    "remote_sdxl_sofa_gen.sh",
    "generate_sofa.py",
    "remote_sdxl_orchestrate.sh",
    "remote_sdxl_orchestrate_sbatch.sh",
    "remote_sdxl_vcheck.sh",
]

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("speed.encs.concordia.ca", username=USER, password=PW, timeout=30)

sftp = c.open_sftp()
try:
    sftp.mkdir(SCRIPTS)
except OSError:
    pass
for name in FILES:
    text = (BASE / name).read_text(encoding="utf-8").replace("\r\n", "\n")
    path = f"{SCRIPTS}/{name}"
    with sftp.file(path, "w") as f:
        f.write(text)
    sftp.chmod(path, 0o755)
    print("uploaded", name)
sftp.close()

# Login node: sbatch / scancel / squeue ONLY — no script execution
_, o, _ = c.exec_command(f"squeue -u {USER}", timeout=15)
print(o.read().decode())
c.close()
