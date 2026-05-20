# Multimodal Stroke Outcome Prediction

A multimodal deep learning framework for predicting stroke outcomes from head CT imaging, clinical notes, and tabular patient data. The model predicts discharge and 90-day modified Rankin Scale (mRS) scores, either as binary (good vs. poor outcome) or 7-class ordinal classification.

## Architecture

Three modalities are fused via late fusion:

- **Image**: 3D head CT scans → 3D Vision Transformer (ViT), fine-tuned from a CT foundation model, outputs 768-dim CLS token embedding
- **Tabular**: Patient demographics and medical history → TabPFN embeddings (192-dim, frozen)
- **Text**: Clinical notes (H&P) → large language model encoder with hierarchical chunking, precomputed 3072-dim embeddings (frozen)

Each modality embedding is projected to 512-dim, concatenated, and passed through a 2-layer MLP classifier. Any subset of modalities can be used at training and inference time.

**Fusion options:**
- `linear` (default): late fusion MLP
- `cross_attn`: bidirectional cross-attention between modality pairs (image required)
- `intermediate_fusion`: tabular/text tokens injected into ViT at layer 6

**Outcome targets:**
| `--label_name` | Task |
|---|---|
| `PoorDCmRS02v36` | Binary: poor discharge outcome (mRS 3–6 vs 0–2) |
| `Poor@90dmRS02v36` | Binary: poor 90-day outcome (mRS 3–6 vs 0–2) |
| `DCModifiedRankinScaleatDischargeTotal` | 7-class: discharge mRS 0–6 |
| `@90daymRSScore` | 7-class: 90-day mRS 0–6 |

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: PyTorch ≥ 2.0, MONAI, transformers, tabpfn, yacs, scikit-learn, wandb.

A GPU with ≥ 16 GB VRAM is recommended. Text embedding precomputation requires a GPU with ≥ 24 GB VRAM (for 4-bit quantized LLM inference).

## Data Format

The dataset CSV must contain the following columns:

| Column | Description |
|---|---|
| `img_path` | Absolute path to the CT image file |
| `split` | Integer fold index (e.g. 1=train, 2=val, 3=test) |
| `h&p` | Raw text of the history and physical note |
| Label columns | e.g. `PoorDCmRS02v36`, `DCModifiedRankinScaleatDischargeTotal` |
| Tabular columns | Demographics and medical history (configured via `DEMO_COLS`, `HISTORY_COLS`, `RX_COLS`) |

CT images should be in a format readable by MONAI (NIfTI, DICOM, etc.) and are preprocessed to 96×96×96 with 3 windowing channels.

## Configuration

All paths and hyperparameters are set in a YAML config file. Copy and edit the provided example:

```bash
cp configs/vit_finetune_DC.yaml configs/my_config.yaml
```

Required fields to update:

```yaml
MODEL:
  PRETRAINED: /path/to/pretrained_vit_weights.pth
  DIR: ./model_saved

DATA:
  BASE_PATH: /path/to/image/data
  CSV_PATH: /path/to/dataset.csv
  CACHE_DIR: /path/to/monai/cache
  TEXT_EMBEDDINGS_PATH: /path/to/text_embeddings.pkl
```

Config values can be overridden from the command line with `--opts KEY VALUE`.

## Usage

### 1. Precompute text embeddings

Text embeddings must be precomputed once before training with `--use_text`. Edit the paths at the top of the script, then run:

```bash
CUDA_VISIBLE_DEVICES=0 python precompute_text_embeddings.py
```

Output: a `.pkl` file mapping each patient's `img_path` to a text embedding vector.

### 2. Train

Training uses `torchrun` for distributed execution (works for single-GPU too):

```bash
# All modalities
torchrun --nnodes 1 --nproc_per_node 1 --master_port 12430 main_finetune.py --local_rank 0 \
    --cfg configs/my_config.yaml \
    --model_name vit --classifier linear \
    --label_name PoorDCmRS02v36 --dataset stroke \
    --num_classes 2 --batch_size 32 --max_epochs 15 \
    --base_lr 1e-4 --encoder_lr 1e-5 \
    --use_amp --use_image --use_tabular --use_text \
    --train_split_idx 1 --val_split_idx 2 --test_split_idx 3

# Image only
torchrun ... --use_image

# Tabular only
torchrun ... --use_tabular

# Text only
torchrun ... --use_text
```

**Key arguments:**

| Argument | Description |
|---|---|
| `--cfg` | Path to YAML config file (required) |
| `--use_image / --use_tabular / --use_text` | Enable modalities (at least one required) |
| `--classifier` | `linear` (default), `cross_attn`, or `intermediate_fusion` |
| `--label_name` | Outcome target (see table above) |
| `--num_classes` | 2 for binary, 7 for ordinal |
| `--ordinal_loss` | Enable Gaussian soft-label ordinal loss (for 7-class) |
| `--ordinal_coverage` | Gaussian coverage for soft labels, default 0.80 |
| `--lock` | Freeze the vision encoder backbone |
| `--use_amp` | Mixed precision training |
| `--train_split_idx / --val_split_idx / --test_split_idx` | Fold indices (space-separated for multiple) |

### 3. Outputs

- Model checkpoints: `model_saved/{run_name}.pt`
- Predictions: `preds_pkl/{run_name}_preds.pkl` (dict with `preds`, `targets`, `fnames`)

## Ordinal Loss Functions

For 7-class mRS prediction (`--ordinal_loss`), three loss functions are available in `src/losses/ordinal_loss.py`:

- **SoftOrdinalCrossEntropyLoss** (default): replaces hard one-hot labels with Gaussian soft labels centred on the true class, penalising distant predictions more
- **CORALLoss**: predicts K−1 cumulative binary thresholds (P(y > k)) enforcing ordinal consistency
- **EMDLoss**: Earth Mover's Distance / Wasserstein-1, directly minimises cumulative distribution shift
- **CombinedOrdinalLoss**: weighted combination of SoftCE and EMD

## Pretrained ViT Weights

The vision encoder is initialised from a CT foundation model pretrained via masked autoencoding on a large head CT corpus. Pretrained weights are not included in this repository. Set `MODEL.PRETRAINED` in your config to point to the weights file.

## Citation

If you use this code, please cite:

```
[citation to be added upon publication]
```
