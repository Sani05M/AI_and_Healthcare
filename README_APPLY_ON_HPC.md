# SFT-only recovery patch

The patch creates a separate recovery experiment and preserves the completed 2K experiment/checkpoint.

## 1. Copy and apply the patch

From Windows PowerShell:

```powershell
scp "$env:USERPROFILE\Downloads\cxr_sft_recovery.patch" bodhi_chakraborty_x3t@boston-lab:~/AI_Healthcare/Major_Project/
```

On the HPC:

```bash
cd ~/AI_Healthcare/Major_Project
source .venv/bin/activate
export TMPDIR="$HOME/tmp" TEMP="$HOME/tmp" TMP="$HOME/tmp"
git apply --check cxr_sft_recovery.patch
git apply cxr_sft_recovery.patch
python scripts/apply_sft_recovery_patch.py
```

The installer makes a backup of `src/training/local_trainer.py` and stops without writing if expected code anchors are missing or an existing recovery file would be overwritten.

## 2. Validate before training

```bash
python -m py_compile \
  src/training/local_trainer.py \
  scripts/run_image_level_federated_sft_recovery_2000.py \
  scripts/evaluate_base_sft_recovery_50.py \
  scripts/evaluate_global_sft_recovery_50.py \
  scripts/compare_sft_recovery_50.py

python scripts/preflight_2000.py
python scripts/run_image_level_federated_sft_recovery_2000.py --dry-run
```

Do not launch if any command fails.

## 3. Train

Check your own queue and current GPU usage:

```bash
squeue -u "$USER"
nvidia-smi
```

Then launch the isolated recovery run:

```bash
mkdir -p logs
nohup ./start_federated_sft_recovery_2000.sh \
  > logs/federated_sft_recovery_2000_launcher.log 2>&1 < /dev/null &
echo $! > logs/federated_sft_recovery_2000_launcher.pid
tail -f logs/federated_sft_recovery_2000_launcher.log
```

The recovery uses the existing 2,000 image/report pairs (667/667/666 across three clients), one local epoch, learning rate `5e-6`, a fresh QLoRA adapter (rank 8, alpha 16), and no text-only Teacher-feedback generation. It does not load the old adapter and does not full-fine-tune all Student parameters.

## 4. Evaluate both models on the same 50 images

After the recovery training finishes, run each evaluator on a GPU allocation, one at a time:

```bash
srun --partition=gpu --gres=gpu:1 --exclusive --ntasks=1 --cpus-per-task=8 --mem=0 --time=04:00:00 \
  python scripts/evaluate_base_sft_recovery_50.py --limit 50 --seed 42 --max-new-tokens 192

srun --partition=gpu --gres=gpu:1 --exclusive --ntasks=1 --cpus-per-task=8 --mem=0 --time=04:00:00 \
  python scripts/evaluate_global_sft_recovery_50.py --limit 50 --seed 42 --max-new-tokens 192
```

The base evaluator reuses the saved validation sample manifest from the previous matched evaluation. The recovery global evaluator uses seed 42 on the same validation manifest. The comparison script verifies that sample IDs and reference reports match before comparing.

## 5. Create the comparison CSV and inspect output

```bash
python scripts/compare_sft_recovery_50.py
```

It writes `outputs/recovery_sft_only_2000_comparison.csv` and prints BLEU/ROUGE metrics, unique-report counts, mean report lengths, and lexical mentions of selected findings/devices.

Manually inspect the CSV for unsupported device mentions and missed findings. Keyword counts are lexical mentions, not clinical labels; BLEU/ROUGE are not clinical accuracy metrics. Do not claim clinical improvement without appropriate clinical metrics and expert review.

If the new federated model still performs worse than the base model, do not keep retraining blindly. Use the base as the safer inference baseline and report the federated model's measured limitations.
