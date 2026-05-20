#!/bin/bash

# =============================================================================
# Training Script for Multimodal Stroke Model
# =============================================================================
#
# All output files use a unified naming pattern with folder organization:
#
#   FOLDER_NAME = {label}_{modality}
#   RUN_NAME = {label}_{modality}_s{seed}
#
# This creates:
#   - SLURM logs:    slurm_log/{FOLDER_NAME}/{RUN_NAME}.out/.err
#   - Predictions:   preds_pkl/{FOLDER_NAME}/{RUN_NAME}_preds.pkl
#   - Model:         model_saved/{FOLDER_NAME}/{RUN_NAME}.pt
#   - Classifier:    model_saved/{FOLDER_NAME}/{RUN_NAME}_classifier.pt
#
# =============================================================================

# List of label names and seeds
label_names=('Poor@90dmRS02v36' '@90daymRSScore' 'DCModifiedRankinScaleatDischargeTotal' 'PoorDCmRS02v36') #'Poor@90dmRS02v36'

# =============================================================================
# FOLD CONFIGURATION
#
# Splits: 1 = train, 2 = val, 3 = test (fixed)
# Multiple seeds for robustness.
# =============================================================================

seeds=(42)
train_indices=("1")
val_indices=(2)
test_indices=(3)

# =============================================================================
# FUSION TYPE - Toggle between fusion architectures
# =============================================================================
#   "late"         --model_name vit  --classifier linear
#                  ViT CLS token + tabular/text projected and fused via MLP
#
#   "intermediate" --model_name vit_intermediate  --classifier intermediate_fusion
#                  Tabular/text injected as tokens into ViT at layer 6;
#                  all modalities interact via self-attention before classification
# =============================================================================
FUSION_TYPE="late"   # <-- change to "intermediate" to switch architectures

if [ "$FUSION_TYPE" == "late" ]; then
    model_name="vit"
    classifier_name="linear"
    fusion_label="late"
elif [ "$FUSION_TYPE" == "intermediate" ]; then
    model_name="vit_intermediate"
    classifier_name="intermediate_fusion"
    fusion_label="intermediate"
else
    echo "Error: FUSION_TYPE must be 'late' or 'intermediate' (got '${FUSION_TYPE}')"
    exit 1
fi

# ========================================================================
# MODALITY CONFIGURATION - Choose one of the following:
# ========================================================================

# Option 1: Image only
#MODALITY_FLAGS="--use_image"
#modality_label="image_only"

# Option 2: Tabular only
MODALITY_FLAGS="--use_tabular"
modality_label="tabular_only_nihss_only"

# Option 3: Text only
#MODALITY_FLAGS="--use_text"
#modality_label="text_only"

# Option 4: Image + Tabular
#MODALITY_FLAGS="--use_image --use_tabular"
#modality_label="image_tabular"

# Option 5: Image + Text
#MODALITY_FLAGS="--use_image --use_text"
#modality_label="image_text"

# Option 6: Tabular + Text
#MODALITY_FLAGS="--use_tabular --use_text"
#modality_label="tabular_text"

# Option 7: Image + Tabular + Text (all modalities)
#MODALITY_FLAGS="--use_image --use_text --use_tabular"
#modality_label="image_text_tab"

# ========================================================================

# Create log directory
mkdir -p ../slurm_log

# Loop through each fold
for i in "${!seeds[@]}"; do
    seed=${seeds[$i]}
    train_idx=${train_indices[$i]}
    val_idx=${val_indices[$i]}
    test_idx=${test_indices[$i]}

    for label in "${label_names[@]}"; do

        # ================================================================
        # UNIFIED NAMING - Used for ALL output files
        # ================================================================
        FOLDER_NAME="${label}_${modality_label}_${fusion_label}_no_treat"
        RUN_NAME="${label}_${modality_label}_${fusion_label}_no_treat_s${seed}"

        echo "=============================================="
        echo "Submitting: ${RUN_NAME}"
        echo "  Label: ${label}"
        echo "  Modality: ${modality_label}"
        echo "  Seed: ${seed}"
        echo "  Folder: ${FOLDER_NAME}"
        echo "=============================================="

        # Set number of classes based on label
        if [ "$label" == "PoorDCmRS02v36" ] || [ "$label" == "Poor@90dmRS02v36" ]; then
            num_classes=2
            ORDINAL_FLAGS=""
        elif [ "$label" == "DCModifiedRankinScaleatDischargeTotal" ] || [ "$label" == "@90daymRSScore" ]; then
            num_classes=7
            # Use ordinal loss for 7-class mRS prediction (80% within ±1)
            ORDINAL_FLAGS="--ordinal_loss --ordinal_coverage 0.80" #--ordinal_loss --ordinal_coverage 0.80
        else
            echo "Warning: Unknown label '${label}'. Defaulting to 2 classes."
            num_classes=2
            ORDINAL_FLAGS=""
        fi

        # Create output directories
        mkdir -p ../slurm_log/${FOLDER_NAME}
        mkdir -p ../model_saved/${FOLDER_NAME}
        mkdir -p ../preds_pkl/${FOLDER_NAME}

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${RUN_NAME}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=YOUR_PARTITION
#SBATCH --output=../slurm_log/${FOLDER_NAME}/${RUN_NAME}.out
#SBATCH --error=../slurm_log/${FOLDER_NAME}/${RUN_NAME}.err

# Load W&B API key
export WANDB_API_KEY=\$(cat ~/.wandb_api_key)
export WANDB_MODE=online
export WANDB_CONSOLE=off

# Activate conda env — update the lines below for your cluster and environment
module purge
# module load anaconda3  # uncomment and adjust for your cluster's module system
# source /path/to/conda.sh  # uncomment if conda is not already on PATH
export PYTHONNOUSERSITE=1
unset PYTHONPATH
conda activate YOUR_ENV_NAME

# Debugging flags
export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1
export PYTHONPATH="\$PWD:\$PWD/src:\${PYTHONPATH:-}"
export MASTER_PORT=\$(expr 10000 + \$(echo -n \$SLURM_JOBID | tail -c 4))

echo "=============================================="
echo "RUN_NAME: ${RUN_NAME}"
echo "=============================================="

export CUDA_VISIBLE_DEVICES=0
echo "Label: ${label}"
echo "Modality: ${modality_label}"
echo "Seed: ${seed}"
echo "Num classes: ${num_classes}"
echo ""
echo "Output files will be:"
echo "  Model:       model_saved/${FOLDER_NAME}/${RUN_NAME}.pt"
echo "  Classifier:  model_saved/${FOLDER_NAME}/${RUN_NAME}_classifier.pt"
echo "  Predictions: preds_pkl/${FOLDER_NAME}/${RUN_NAME}_preds.pkl"
echo "  SLURM log:   slurm_log/${FOLDER_NAME}/${RUN_NAME}.out"
echo "=============================================="

python -m torch.distributed.run --nnodes 1 --nproc_per_node 1 --master_port \${MASTER_PORT} ../main_finetune.py --local_rank 0 \\
    --model_name "${model_name}" --batch_size 64 --num_workers 4 --max_epochs 5 --encoder_lr 0.00001 --base_lr 0.0001 --use_wandb \\
    --cfg ../configs/vit_finetune_DC.yaml \\
    --optimizer "AdamW" --scheduler "cosine" --weight_decay 0.01 --grad_clip 1.0 \\
    --percent "${FOLDER_NAME}/${RUN_NAME}" --wandb_project "headct_ft" \\
    --classifier "${classifier_name}" --label_name "${label}" --dataset "stroke" --seed ${seed} \\
    --filename "${RUN_NAME}" --num_classes ${num_classes} --use_amp \\
    --train_split_idx ${train_idx} --val_split_idx ${val_idx} --test_split_idx ${test_idx} \\
    --opts MODEL.SAVE_NAME "${FOLDER_NAME}/${RUN_NAME}.pt" \\
    ${MODALITY_FLAGS} ${ORDINAL_FLAGS}
EOF
    done
done

echo ""
echo "=============================================="
echo "All jobs submitted!"
echo "=============================================="
echo ""
echo "Monitor with: squeue -u \$USER"
echo ""
echo "Output files organized by folder: {label}_{modality}/{label}_{modality}_s{seed}"
echo "Example folder: Poor@90dmRS02v36_image_text_tab/"
echo "Example file:   Poor@90dmRS02v36_image_text_tab_s42.pt"
echo ""
echo "Find all files for a modality:"
echo "  ls slurm_log/Poor@90dmRS02v36_image_text_tab/"
echo "  ls model_saved/Poor@90dmRS02v36_image_text_tab/"
echo "  ls preds_pkl/Poor@90dmRS02v36_image_text_tab/"
