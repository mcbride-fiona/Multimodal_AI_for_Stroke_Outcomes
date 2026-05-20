#!/bin/bash
#SBATCH --job-name=remove_noise
#SBATCH --partition cpu_dev,cpu_short,cpu_medium,cpu_long,gpu4_dev,gpu4_short,gpu4_medium,gpu4_long,gpu8_medium,gpu8_long,a100_dev,a100_short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
##SBATCH --ntasks-per-node=1
#SBATCH --time=4:00:00
#SBATCH --mem-per-cpu=16G
#SBATCH --output=../log/remove_noise.out
#SBATCH --error=../log/remove_noise.err
#SBATCH --array=0-75   # Adjust based on number of chunks needed

#CSV="/gpfs/data/denizlab/Users/hh2740/git_backups/MedSSL-3D/Stroke_Dataset/df_mRS_image_extra_denoise.csv"
CSV="/gpfs/data/denizlab/Users/hh2740/git_backups/MedSSL-3D/Stroke_Dataset/selected_nifti_per_mrn_cleaned_v2.csv"
OUT="/gpfs/data/razavianlab/data/headCT/nifti_stroke_extra_filter_new_cleaned_v2"
RESULTS_DIR="/gpfs/data/razavianlab/data/headCT/nifti_stroke_extra_filter_new_cleaned_v2"

CHUNK_SIZE=100   # rows per array task

source activate head_ct   # or conda/mamba/etc.

module load cuda/11.8
module load gcc/10.2.0

# debugging flags (optional)
export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1

python remove_noise.py \
  --csv "$CSV" \
  --out-dir "$OUT" \
  --mode simple \
  --chunk-size $CHUNK_SIZE \
  --chunk-idx $SLURM_ARRAY_TASK_ID \
  --skip-existing \
  --results-csv "${RESULTS_DIR}/results_chunk_${SLURM_ARRAY_TASK_ID}.csv"