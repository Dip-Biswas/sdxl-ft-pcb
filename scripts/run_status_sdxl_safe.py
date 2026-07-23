#!/usr/bin/env python3
"""
Check SDXL job status. Runs locally on your PC.

REMOTE (speed-submit login): ONLY squeue + sacct — never Python, never scripts.
See Speed manual Job Management: nag-devops.github.io/speed-hpc/#job-management
"""
import os
import paramiko

PW = os.environ["SPEED_PASS"]
# Strict: Slurm queries only. No tail, no test, no script files on login.
CMD = "squeue -u b_shuvod; sacct -u b_shuvod --starttime=now-24hours --format=JobID,JobName%12,State,Elapsed -n -P 2>/dev/null | grep -E 'sdxl|pcb' | tail -15"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("speed.encs.concordia.ca", username="b_shuvod", password=PW, timeout=20)
_, o, _ = c.exec_command(CMD, timeout=20)
print(o.read().decode("utf-8", "replace"))
c.close()
print("\n(logs/checkpoints live on /speed-scratch/b_shuvod/sdxl-ft — inspect via SLURM job, not login Python)")
