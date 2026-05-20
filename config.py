import os
import yaml
from yacs.config import CfgNode as CN

_C = CN()

# Base config files
_C.BASE = ['']

# -----------------------------------------------------------------------------
# Data Settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
# Batch size for a single GPU
_C.DATA.BATCH_SIZE = 8
# Train csv path
_C.DATA.BASE_PATH = ''  # Path to directory containing image files
_C.DATA.CSV_PATH = ''   # Path to dataset CSV file
_C.DATA.PIN_MEMORY = True
_C.DATA.NUM_WORKERS = 4
_C.DATA.CACHE_NUM = -1
_C.DATA.CACHE_RATE = 1.
_C.DATA.CACHE_DIR = ''  # Path for MONAI PersistentDataset cache
_C.DATA.DATASET = 'stroke'
_C.DATA.TEXT_EMBEDDINGS_PATH = ''  # Path to precomputed text embeddings .pkl file
_C.DATA.FEW_SHOTS = -1
_C.DATA.NUM_CLASSES = 2
_C.DATA.DEMO_COLS = []
_C.DATA.HISTORY_COLS = []
_C.DATA.RX_COLS = []
_C.DATA.TEXT_COL = 'h&p'
_C.DATA.NUM_TABPFN_FEATURES = 192
_C.DATA.TRAIN_SPLIT_IDX = [1]
_C.DATA.VAL_SPLIT_IDX = [2]
_C.DATA.TEST_SPLIT_IDX = [3]

# -----------------------------------------------------------------------------
# General Model Settings
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Model type
_C.MODEL.NAME  = 'vit'
# Pretrained model path to load
_C.MODEL.PRETRAINED = None
# Model save directoy
_C.MODEL.DIR = './model_saved'  # Directory for saving model checkpoints
# Model save name
_C.MODEL.SAVE_NAME = 'debug.pt'
# Region of Interest
_C.MODEL.ROI = [96, 96, 96]
# Input channels
_C.MODEL.IN_CHANS = 3
# Sliding windows batch size
_C.MODEL.SW_BATCH_SIZE = 2
# Sliding windows overlap
_C.MODEL.INFER_OVERLAP = 0.5
_C.MODEL.USE_TEXT = False

# -----------------------------------------------------------------------------
# VIT Settings
# -----------------------------------------------------------------------------
_C.VIT = CN()
# Input size
_C.VIT.INPUT_SIZE = [96, 96, 96]
# Patch size
_C.VIT.PATCH_SIZE = [12, 12, 12]
# Input channels
_C.VIT.IN_CHANS = 3
# Dropout rate
_C.VIT.DROPOUT_RATE = 0.
# Patch embedding layer type
_C.VIT.PATCH_EMBED = 'conv'
# Position embedding layer type
_C.VIT.POS_EMBED = 'sincos'
# Normalization Layer
_C.VIT.NORM_LAYER = 'layernorm'
# Spatial dimension of input
_C.VIT.SPATIAL_DIMS = 3

# ViT depth
_C.VIT.NUM_LAYERS = 12
# ViT number of multi-heads
_C.VIT.NUM_HEADS = 12
# ViT hidden dimension
_C.VIT.HIDDEN_SIZE = 768
# ViT MLP layer dimension
_C.VIT.MLP_DIM = 3072
# ViT number of patches splitting for inference
_C.VIT.NUM_PATCHES = 8
# ViT register tokens
_C.VIT.NUM_REGISTER_TOKENS = 0
# ViT patches splitting overlap
_C.VIT.PATCHES_OVERLAP = 0.2
# ViT pooling
_C.VIT.POOLING = 'cls'
# ViT classification
_C.VIT.CLASSIFICATION = False
# Bias
_C.VIT.USE_BIAS = False

# -----------------------------------------------------------------------------
# Text Encoder Settings
# -----------------------------------------------------------------------------
_C.TEXT = CN()
_C.TEXT.MODEL_NAME = 'meta-llama/Llama-3.1-8B'
_C.TEXT.USE_QUANTIZATION = True
_C.TEXT.POOLING_STRATEGY = 'mean'
_C.TEXT.MAX_LENGTH = 3072

# -----------------------------------------------------------------------------
# Training Settings
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
# Epoch
_C.TRAIN.MAX_EPOCHS = 100
# Validation every N epochs
_C.TRAIN.VAL_EVERY = 10
# Base learning rate
_C.TRAIN.BASE_LR = 0.00001 #1.5e-3
# Minimum learning rate
_C.TRAIN.MIN_LR = 1.5e-7
# Weight decay
_C.TRAIN.WEIGHT_DECAY = 0.04
_C.TRAIN.WEIGHT_DECAY_END = 0.4
# AdawmW beta values
_C.TRAIN.BETA1 = 0.9
_C.TRAIN.BETA2 = 0.95
# Momentum
_C.TRAIN.MOMENTUM = 0.9
# Loss type
_C.TRAIN.LOSS = 'l1'
# Enable CORAL loss
_C.TRAIN.USE_CORAL = False
# Use modality-level self-attention before MLP fusion (late fusion only)
_C.TRAIN.USE_CROSS_ATTN = False
# Layer index at which to inject cross-modal tokens (for vit_intermediate)
_C.TRAIN.INJECTION_LAYER = 6
# Contrastive loss temperature
_C.TRAIN.TEMPERATURE = 0.5
# Optimizer type
_C.TRAIN.OPTIMIZER = 'AdamW'
# Schduler type
_C.TRAIN.SCHEDULER = 'cosine'
# Percentage of linear warmup
_C.TRAIN.PER_WARMUP = 0.05
# Gradient clip
_C.TRAIN.GRAD_CLIP = 1.0
# Freeze last layer epochs
_C.TRAIN.FREEZE_LAST_LAYER = 1
# LORA
_C.TRAIN.LORA = False
# Lock backbone
_C.TRAIN.LOCK = False
# Downstream classifier layer 
_C.TRAIN.CLASSIFIER = 'linear'
# Downstream Label Name
_C.TRAIN.LABEL_NAME = 'PoorDCmRS02v36'

# -----------------------------------------------------------------------------
# Logging Settings
# -----------------------------------------------------------------------------
_C.LOG = CN()
# Logging directory
_C.LOG.OUTPUT_DIR = './log'
# Logging file save name
_C.LOG.FILENAME = 'ViT_HeadCT'

# -----------------------------------------------------------------------------
# wandb Settings
# -----------------------------------------------------------------------------
_C.WANDB = CN()
# enable wandb
_C.WANDB.WANDB_ENABLE = False
# wandb project name
_C.WANDB.PROJECT = 'ViT_HeadCT'

# -----------------------------------------------------------------------------
# Misc Settings
# -----------------------------------------------------------------------------
# Seed to ensure reproducibility
_C.SEED = 42
# Enable Pytorch automatic mixed precision
_C.AMP_ENABLE = False
# local rank for distributed training
_C.LOCAL_RANK = 0
# Path to output folder
_C.OUTPUT = ''
# Tag of experiment
_C.TAG = 'default'
# Percentage Tag
_C.PERCENT = 'None'


def _update_config_from_file(config, cfg_file):
    config.defrost()
    with open(cfg_file, 'r') as f:
        yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)

    for cfg in yaml_cfg.setdefault('BASE', ['']):
        if cfg:
            _update_config_from_file(
                config, os.path.join(os.path.dirname(cfg_file), cfg)
            )
    print('=> merge config from {}'.format(cfg_file))
    config.merge_from_file(cfg_file)
    config.freeze()


def update_config(config, args):
    _update_config_from_file(config, args.cfg)

    config.defrost()
    if args.opts:
        config.merge_from_list(args.opts)

    def _check_args(name):
        if hasattr(args, name) and eval(f'args.{name}'):
            return True
        return False

    # merge from specific arguments
    if _check_args('percent'):
        config.PERCENT = args.percent
    if _check_args('dataset'):
        config.DATA.DATASET = args.dataset
    if _check_args('batch_size'):
        config.DATA.BATCH_SIZE = args.batch_size
    if _check_args('few_shots'):
        config.DATA.FEW_SHOTS = args.few_shots
    if _check_args('num_workers'):
        config.DATA.NUM_WORKERS = args.num_workers
    if _check_args('csv_path'):
        config.DATA.CSV_PATH = args.csv_path
    if _check_args('optimizer'):
        config.TRAIN.OPTIMIZER = args.optimizer
    if _check_args('scheduler'):
        config.TRAIN.SCHEDULER = args.scheduler
    if _check_args('max_epochs'):
        config.TRAIN.MAX_EPOCHS = args.max_epochs
    if _check_args('grad_clip'):
        config.TRAIN.GRAD_CLIP = args.grad_clip
    if _check_args('base_lr'):
        config.TRAIN.BASE_LR = args.base_lr
    if _check_args('min_lr'):
        config.TRAIN.MIN_LR = args.min_lr
    if _check_args('weight_decay'):
        config.TRAIN.WEIGHT_DECAY = args.weight_decay
    if _check_args('lock'):
        config.TRAIN.LOCK = args.lock
    if hasattr(args, 'injection_layer') and args.injection_layer is not None:
        config.TRAIN.INJECTION_LAYER = args.injection_layer
    if _check_args('use_cross_attn'):
        config.TRAIN.USE_CROSS_ATTN = args.use_cross_attn
    if _check_args('pooling'):
        config.VIT.POOLING = args.pooling
    if _check_args('seed'):
        config.SEED = args.seed
    if _check_args('use_amp'):
        config.AMP_ENABLE = args.use_amp
    if _check_args('use_wandb'):
        config.WANDB.WANDB_ENABLE = args.use_wandb
    if _check_args('wandb_project'):
        config.WANDB.PROJECT = args.wandb_project
    if _check_args('model_name'):
        config.MODEL.NAME = args.model_name
    if _check_args('model_load_path'):
        config.MODEL.PRETRAINED = args.model_load_path
    if _check_args('label_name'):
        config.TRAIN.LABEL_NAME = args.label_name
    if _check_args('classifier'):
        config.TRAIN.CLASSIFIER = args.classifier
    if _check_args('filename'):
        config.LOG.FILENAME = args.filename
    if _check_args('num_classes'):
        config.DATA.NUM_CLASSES = args.num_classes
    if _check_args('train_split_idx'):
        config.DATA.TRAIN_SPLIT_IDX = args.train_split_idx
    if _check_args('val_split_idx'):
        config.DATA.VAL_SPLIT_IDX = args.val_split_idx
    if _check_args('test_split_idx'):
        config.DATA.TEST_SPLIT_IDX = args.test_split_idx

    # set local rank for distributed training
    config.LOCAL_RANK = args.local_rank

    # output folder
    #config.OUTPUT = os.path.join(config.OUTPUT, config.MODEL.TYPE, config.TAG)
    config.OUTPUT = os.path.join(config.OUTPUT)

    config.freeze()


def get_config(args):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    config = _C.clone()
    update_config(config, args)

    return config
