#!/encs/bin/bash
# Orchestrate: wait for PCB prep, submit train, wait, submit sofa gen, then stop.
# Runs on speed-submit ONLY to sbatch/wait — all compute is under /speed-scratch via SLURM.
set -euo pipefail
P="/speed-scratch/b_shuvod/sdxl-ft"
SCRIPTS="$P/scripts"
# shellcheck source=scratch_env.sh
source "$SCRIPTS/scratch_env.sh"
LOG=$P/logs/orchestrate.log
mkdir -p "$P/logs"
echo "$(date) orchestrator started" | tee -a "$LOG"

# Ensure PCB prep job exists / running
if [[ ! -f "$P/data/pcb_prep_done.flag" ]]; then
  if ! squeue -u b_shuvod -n pcb-prep | grep -q pcb-prep; then
    echo "$(date) submitting pcb-prep" | tee -a "$LOG"
    sbatch "$SCRIPTS/remote_pcb_prep.sh" | tee -a "$LOG"
  fi
fi

while [[ ! -f "$P/data/pcb_prep_done.flag" ]]; do
  echo "$(date) waiting PCB prep..." | tee -a "$LOG"
  # If prep job finished without flag, resubmit (resume skips existing jpgs)
  if ! squeue -u b_shuvod -n pcb-prep | grep -q pcb-prep; then
    N=$(find "$P/data/pcb100k" -name '*.jpg' 2>/dev/null | wc -l || echo 0)
    echo "$(date) pcb-prep not in queue; jpg=$N — resubmitting" | tee -a "$LOG"
    sbatch "$SCRIPTS/remote_pcb_prep.sh" | tee -a "$LOG"
  fi
  sleep 180
done
echo "$(date) PCB ready" | tee -a "$LOG"

if [[ ! -f "$P/logs/train_done.flag" ]]; then
  if ! squeue -u b_shuvod -n sdxl-ft | grep -q sdxl-ft; then
    echo "$(date) submitting sdxl-ft (A100 80GB)" | tee -a "$LOG"
    sbatch "$SCRIPTS/remote_sdxl_train.sh" | tee -a "$LOG"
  fi
fi

TRAIN_RETRY=$P/logs/train_retry_count
while [[ ! -f "$P/logs/train_done.flag" ]]; do
  echo "$(date) waiting train..." | tee -a "$LOG"
  if ! squeue -u b_shuvod -n sdxl-ft | grep -q sdxl-ft; then
    RETRY=$(cat "$TRAIN_RETRY" 2>/dev/null || echo 0)
    if [[ "$RETRY" -ge 8 ]]; then
      echo "$(date) train auto-resubmit limit ($RETRY) reached — fix logs and reset $TRAIN_RETRY" | tee -a "$LOG"
      sleep 600
    else
      echo "$((RETRY + 1))" > "$TRAIN_RETRY"
      echo "$(date) no sdxl-ft in queue; submitting train (attempt $((RETRY + 1)))" | tee -a "$LOG"
      sbatch "$SCRIPTS/remote_sdxl_train.sh" | tee -a "$LOG"
    fi
  fi
  squeue -u b_shuvod | tee -a "$LOG" || true
  sleep 300
done
echo "$(date) train ready" | tee -a "$LOG"

if [[ ! -f "$P/logs/sofa_gen_done.flag" ]]; then
  if ! squeue -u b_shuvod -n sdxl-sofa | grep -q sdxl-sofa; then
    echo "$(date) submitting sofa gen" | tee -a "$LOG"
    sbatch "$SCRIPTS/remote_sdxl_sofa_gen.sh" | tee -a "$LOG"
  fi
fi

SOFA_RETRY=$P/logs/sofa_retry_count
while [[ ! -f "$P/logs/sofa_gen_done.flag" ]]; do
  echo "$(date) waiting sofa gen..." | tee -a "$LOG"
  if ! squeue -u b_shuvod -n sdxl-sofa | grep -q sdxl-sofa; then
    RETRY=$(cat "$SOFA_RETRY" 2>/dev/null || echo 0)
    if [[ "$RETRY" -ge 8 ]]; then
      echo "$(date) sofa auto-resubmit limit ($RETRY) reached — fix logs and reset $SOFA_RETRY" | tee -a "$LOG"
      sleep 600
    else
      echo "$((RETRY + 1))" > "$SOFA_RETRY"
      echo "$(date) no sdxl-sofa in queue; submitting sofa gen (attempt $((RETRY + 1)))" | tee -a "$LOG"
      sbatch "$SCRIPTS/remote_sdxl_sofa_gen.sh" | tee -a "$LOG"
    fi
  fi
  sleep 120
done

echo "$(date) ALL REQUESTED WORK DONE (FT + sofa images). STOPPING." | tee -a "$LOG"
exit 0
