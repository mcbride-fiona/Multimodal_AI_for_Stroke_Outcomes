import os
import json
import random
import warnings
import argparse
import wandb
import pickle
import numpy as np
from logger import create_logger
from config import get_config

from src.utils.misc import load_model, init_distributed_mode, cleanup, set_requires_grad_false
from src.utils.pos_embed import interpolate_pos_embed
from src.utils.optimizers import get_optimizer
from src.utils.lr_sched import get_lr_scheduler

from src.data.transforms import vit_transforms
from src.data.datasets import get_finetune_dataloaders

from src.models.layers.norm_layers import RMSNorm
from src.models.vit import ViT
from src.models.text_encoder import ClinicalTextEncoder

from src.losses.ordinal_loss import SoftOrdinalCrossEntropyLoss

from monai.config import print_config

from engine_finetune import *

import torch
import torch.nn as nn
import torch.distributed as dist

print_config()

def parse_option():
    parser = argparse.ArgumentParser('MONAI training and evaluation script', add_help=False)
    parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file')
    parser.add_argument(
        "--opts",
        help="Modify config options using the command-line",
        default=None,
        nargs='+',
    )
    
    parser.add_argument("--percent", type=str, help='percent tag for plotting')
    
    # distributed training
    parser.add_argument("--local_rank", type=int, required=True, help='local rank for DistributedDataParallel')
    parser.add_argument('--dist-backend', default='nccl', help='used to set up distributed backend')
    parser.add_argument('--dist-url', default='env://', help='url used to set up distributed training')
    parser.add_argument("--seed", type=int, help='seed')
    parser.add_argument("--use_amp", action='store_true')
    
    # wandb configs
    parser.add_argument("--use_wandb", action='store_true')
    parser.add_argument("--filename", type=str, default="monai-test")
    parser.add_argument("--wandb_project", type=str, default="monai-test")
    
    # model parameters
    parser.add_argument("--model_name", type=str, help='model name')
    parser.add_argument("--model_load_path", type=str, help='path to trained model')
    parser.add_argument("--classifier", type=str, help='classifier name (linear or attentive)')
    parser.add_argument("--label_name", type=str, help='label name for downstream tasks')
    parser.add_argument("--optimizer", type=str, help='training optimizer')
    parser.add_argument("--scheduler", type=str, help='learning rate scheduler')
    parser.add_argument("--base_lr", type=float, help='base learning rate')
    parser.add_argument("--min_lr", type=float, help='minimum learning rate')
    parser.add_argument("--weight_decay", type=float, help='max epoch')
    parser.add_argument("--grad_clip", type=float, help='gradient clipping')
    parser.add_argument("--batch_size", type=int, help='batch size')
    parser.add_argument("--num_workers", type=int, help='number of workers for dataloader')
    parser.add_argument("--num_classes", type=int, help='number of classes')
    parser.add_argument("--max_epochs", type=int, help='max epoch')
    parser.add_argument("--lock", action='store_true')
    
    # dataset parameters
    parser.add_argument('--dataset', type=str, help='dataset name')
    parser.add_argument('--csv_path', type=str, help='path to csv file')
    parser.add_argument('--val_csv_path', type=str, help='path to val csv file')
    parser.add_argument('--test_csv_path', type=str, help='path to test csv file')
    parser.add_argument("--few_shots", type=int, help='number of few shots')
    
    # cross-validation split indices
    parser.add_argument('--train_split_idx', type=int, nargs='+', help='indices for train split')
    parser.add_argument('--val_split_idx', type=int, nargs='+', help='indices for val split')
    parser.add_argument('--test_split_idx', type=int, nargs='+', help='indices for test split')
    
    # Modality flags
    parser.add_argument("--use_image", action='store_true', help='enable image encoder')
    parser.add_argument("--use_tabular", action='store_true', help='enable tabular features')
    parser.add_argument("--use_text", action='store_true', help='enable text encoder')
    
    # Text encoder parameters (only needed if use_text is True)
    parser.add_argument("--text_model", type=str, default="meta-llama/Llama-3.1-8B", help='text encoder model')
    parser.add_argument("--text_pooling", type=str, default="mean", help='pooling strategy (mean, cls, hierarchical)')
    parser.add_argument("--text_quantization", action='store_true', help='use 4-bit quantization')

    # Ordinal loss parameters (for 7-class mRS prediction)
    parser.add_argument("--ordinal_loss", action='store_true',
                        help='Use soft ordinal cross-entropy loss (recommended for mRS 0-6)')
    parser.add_argument("--ordinal_sigma", type=float, default=None,
                        help='Gaussian sigma for soft labels (default: computed for 80%% within ±1)')
    parser.add_argument("--ordinal_coverage", type=float, default=0.80,
                        help='Desired coverage within ±1 for sigma computation (default: 0.80)')
    parser.add_argument("--no_class_weights", action='store_true',
                        help='Disable class weights in loss function (recommended with ordinal loss)')

    # Discriminative learning rate for pretrained encoder
    parser.add_argument("--encoder_lr", type=float, default=None,
                        help='Separate learning rate for ViT encoder (default: same as base_lr)')

    # Intermediate fusion
    parser.add_argument("--injection_layer", type=int, default=None,
                        help='ViT layer index at which to inject cross-modal tokens (default: 6)')

    # Late fusion cross-attention
    parser.add_argument("--use_cross_attn", action='store_true',
                        help='apply self-attention over modality tokens before MLP fusion (late fusion only)')

    args, unparsed = parser.parse_known_args()
    config = get_config(args)
    return args, config


def main(config, wandb_run):
    # Define parameters
    max_epochs = config.TRAIN.MAX_EPOCHS
    val_every = config.TRAIN.VAL_EVERY
    
    # Create dataloaders
    imtrans = vit_transforms(config, mode='train')
    imvals = vit_transforms(config, mode='val')
    imtests = vit_transforms(config, mode='test')
    
    augs = [imtrans, imvals, imtests]
    
    if config.DATA.FEW_SHOTS == -1:
        train_loader, val_loader, test_loader, class_weights = get_finetune_dataloaders(config, augs)
    
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ========================================================================
    # Modality Configuration - NOW FLEXIBLE!
    # ========================================================================
    use_image = args.use_image if hasattr(args, 'use_image') else False
    use_tabular = args.use_tabular if hasattr(args, 'use_tabular') else False
    use_text = args.use_text if hasattr(args, 'use_text') else False
    
    # Validate at least one modality is enabled
    if not (use_image or use_tabular or use_text):
        raise ValueError("Must enable at least one modality! Use --use_image, --use_tabular, or --use_text")
    
    logger.info("="*80)
    logger.info(f"Modality Configuration:")
    logger.info(f"  Image:    {use_image}")
    logger.info(f"  Tabular:  {use_tabular}")
    logger.info(f"  Text:     {use_text}")
    logger.info("="*80)
    
    # ========================================================================
    # Text Dimension Setup
    # ========================================================================
    text_encoder = None
    text_dim = 0
    if use_text:
        logger.info("Text modality ENABLED: Using pre-computed text embeddings")
        _precomputed_path = config.DATA.TEXT_EMBEDDINGS_PATH
        import pickle
        with open(_precomputed_path, 'rb') as _f:
            _sample = pickle.load(_f)
        _first_key = list(_sample.keys())[0]
        text_dim = _sample[_first_key].shape[0]
        del _sample
        logger.info(f"Auto-detected text dimension from pkl: {text_dim}")
    else:
        logger.info("Text modality DISABLED")
    
    # ========================================================================
    # Vision Encoder - CONDITIONAL!
    # ========================================================================
    model = None
    dim = 0
    
    if use_image:
        logger.info("Image modality ENABLED: Initializing vision encoder")
        
        if config.MODEL.NAME == "vit":
            if config.VIT.NORM_LAYER == 'layernorm':
                norm_layer = nn.LayerNorm
            elif config.VIT.NORM_LAYER == 'rmsnorm':
                norm_layer = RMSNorm
            else:
                raise ValueError(f"Normalization layer {config.VIT.NORM_LAYER} not supported")
            
            model = ViT(
                img_size=config.VIT.INPUT_SIZE,
                patch_size=config.VIT.PATCH_SIZE,
                hidden_size=config.VIT.HIDDEN_SIZE,
                mlp_dim=config.VIT.MLP_DIM,
                num_layers=config.VIT.NUM_LAYERS,
                num_heads=config.VIT.NUM_HEADS,
                in_chans=config.VIT.IN_CHANS,
                dropout_rate=config.VIT.DROPOUT_RATE,
                spatial_dims=config.VIT.SPATIAL_DIMS,
                patch_embed=config.VIT.PATCH_EMBED,
                pos_embed=config.VIT.POS_EMBED,
                classification=config.VIT.CLASSIFICATION,
                num_classes=config.DATA.NUM_CLASSES,
                post_activation="Tanh",
                qkv_bias=config.VIT.USE_BIAS,
                lora=config.TRAIN.LORA,
            ).to(device)
            
            dim = config.VIT.HIDDEN_SIZE
            
            # Load pretrained weights
            if config.MODEL.NAME != "swin":
                load_model(config, model, None, logger)
            
            # Lock backbone if specified
            if config.TRAIN.LOCK:
                set_requires_grad_false(model)
                logger.info("Vision encoder LOCKED (frozen)")
            
            # Lock LoRA parameters
            if config.TRAIN.LORA:
                set_requires_grad_false(model, lora=config.TRAIN.LORA)
            
            # Count trainable parameters in vision encoder
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"Vision encoder trainable parameters: {total_params:,}")
            
        elif config.MODEL.NAME == 'vit_intermediate':
            if config.VIT.NORM_LAYER == 'layernorm':
                norm_layer = nn.LayerNorm
            elif config.VIT.NORM_LAYER == 'rmsnorm':
                norm_layer = RMSNorm
            else:
                raise ValueError(f"Normalization layer {config.VIT.NORM_LAYER} not supported")

            model = ViT(
                img_size=config.VIT.INPUT_SIZE,
                patch_size=config.VIT.PATCH_SIZE,
                hidden_size=config.VIT.HIDDEN_SIZE,
                mlp_dim=config.VIT.MLP_DIM,
                num_layers=config.VIT.NUM_LAYERS,
                num_heads=config.VIT.NUM_HEADS,
                in_chans=config.VIT.IN_CHANS,
                dropout_rate=config.VIT.DROPOUT_RATE,
                spatial_dims=config.VIT.SPATIAL_DIMS,
                patch_embed=config.VIT.PATCH_EMBED,
                pos_embed=config.VIT.POS_EMBED,
                classification=config.VIT.CLASSIFICATION,
                num_classes=config.DATA.NUM_CLASSES,
                post_activation="Tanh",
                qkv_bias=config.VIT.USE_BIAS,
                lora=config.TRAIN.LORA,
            ).to(device)

            dim = config.VIT.HIDDEN_SIZE

            load_model(config, model, None, logger)

            if config.TRAIN.LOCK:
                set_requires_grad_false(model)
                logger.info("Vision encoder LOCKED (frozen)")

            if config.TRAIN.LORA:
                set_requires_grad_false(model, lora=config.TRAIN.LORA)

            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"Vision encoder trainable parameters: {total_params:,}")
            logger.info(f"ViT intermediate fusion: dim={dim}, injection_layer={config.TRAIN.INJECTION_LAYER}")

        else:
            raise ValueError(f"Backbone {config.MODEL.NAME} not supported")
    else:
        logger.info("Image modality DISABLED")
    
    # ========================================================================
    # Tabular Dimension Setup
    # ========================================================================
    tabular_dim = 0
    if use_tabular:
        tabular_dim = config.DATA.NUM_TABPFN_FEATURES
        logger.info(f"Tabular modality ENABLED: Using TabPFN features (dim={tabular_dim})")
    else:
        logger.info("Tabular modality DISABLED")
    
    # ========================================================================
    # Multimodal Classifier
    # ========================================================================
    logger.info(f"Initializing {config.TRAIN.CLASSIFIER} classifier...")
    
    if config.TRAIN.CLASSIFIER == 'linear':
        from src.models.classifier import MultiModalLateFusion
        
        # Check if using CORAL
        use_coral = config.TRAIN.USE_CORAL if hasattr(config.TRAIN, 'USE_CORAL') else False
        use_cross_attn = config.TRAIN.USE_CROSS_ATTN if hasattr(config.TRAIN, 'USE_CROSS_ATTN') else False

        classifier = MultiModalLateFusion(
            dim=dim,
            num_classes=config.DATA.NUM_CLASSES,
            tabular_dim=tabular_dim,
            text_dim=text_dim,
            dropout=0.1,
            use_coral=use_coral,
            use_cross_attn=use_cross_attn,
        ).to(device)
        
    elif config.TRAIN.CLASSIFIER == 'intermediate_fusion':
        from src.models.classifier import IntermediateFusionClassifier

        if not use_image:
            raise ValueError("intermediate_fusion classifier requires --use_image")
        if config.MODEL.NAME != 'vit_intermediate':
            raise ValueError("intermediate_fusion classifier requires --model_name vit_intermediate")

        classifier = IntermediateFusionClassifier(
            hidden_size=config.VIT.HIDDEN_SIZE,
            num_classes=config.DATA.NUM_CLASSES,
            tabular_dim=tabular_dim,
            text_dim=text_dim,
            dropout=0.1,
            use_tabular=use_tabular,
            use_text=use_text,
        ).to(device)

    elif config.TRAIN.CLASSIFIER == 'cross_attn':
        from src.models.cross_attn import MultiModalLateFusion
        
        if use_text:
            raise NotImplementedError("Text features not yet supported for cross_attn classifier")
        
        if not use_image:
            raise ValueError("cross_attn classifier requires image modality")
        
        classifier = MultiModalLateFusion(
            dim=dim,
            num_heads=8,
            num_tokens=32,
            num_classes=config.DATA.NUM_CLASSES,
            fusion_type='gate'
        ).to(device)
    else:
        raise ValueError(f"Classifier {config.TRAIN.CLASSIFIER} not supported")
    
    # Count trainable parameters in classifier
    classifier_params = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    logger.info(f"Classifier trainable parameters: {classifier_params:,}")
    
    # ========================================================================
    # Optimizer and Scheduler Setup
    # ========================================================================
    world_size = dist.get_world_size()
    effective_batch_size = config.DATA.BATCH_SIZE * world_size
    total_steps = len(train_loader) * config.TRAIN.MAX_EPOCHS
    num_warmup_steps = int(config.TRAIN.PER_WARMUP * total_steps)
    
    # Learning rate scaling
    config.defrost()
    config.TRAIN.MIN_LR = config.TRAIN.BASE_LR * 1e-3
    config.freeze()
    
    logger.info(f"Training Configuration:")
    logger.info(f"  Base LR: {config.TRAIN.BASE_LR}")
    if getattr(args, 'encoder_lr', None) is not None:
        logger.info(f"  Encoder LR: {args.encoder_lr}")
    logger.info(f"  Min LR: {config.TRAIN.MIN_LR}")
    logger.info(f"  Effective Batch Size: {effective_batch_size}")
    logger.info(f"  Max Epochs: {config.TRAIN.MAX_EPOCHS}")
    logger.info(f"  Total Steps: {total_steps}")
    logger.info(f"  Warmup Steps: {num_warmup_steps}")
    
    lr = config.TRAIN.BASE_LR
    encoder_lr = getattr(args, 'encoder_lr', None) or lr
    optimizers = []
    schedulers = []

    # Create optimizer for vision encoder (only if using images AND not locked)
    if use_image and model is not None and not config.TRAIN.LOCK:
        optimizer_model = get_optimizer(config, encoder_lr, [model])
        min_lr_model = config.TRAIN.MIN_LR * (encoder_lr / lr) if lr > 0 else config.TRAIN.MIN_LR
        scheduler_model = get_lr_scheduler(
            config, optimizer_model, num_warmup_steps, total_steps, min_lr_model
        )
        optimizers.append(optimizer_model)
        schedulers.append(scheduler_model)
        logger.info(f"Optimizer created for vision encoder (lr={encoder_lr})")

    # Create optimizer for classifier (always needed)
    optimizer_classifier = get_optimizer(config, lr, [classifier])
    min_lr_classifier = config.TRAIN.MIN_LR
    scheduler_classifier = get_lr_scheduler(
        config, optimizer_classifier, num_warmup_steps, total_steps, min_lr_classifier
    )
    optimizers.append(optimizer_classifier)
    schedulers.append(scheduler_classifier)
    logger.info("Optimizer created for classifier")
    
    logger.info(f"Total optimizers: {len(optimizers)}")
    
    # ========================================================================
    # Loss Function
    # ========================================================================
    if config.DATA.NUM_CLASSES != 1:
        # Check if ordinal loss is requested (recommended for mRS 0-6)
        use_ordinal_loss = getattr(args, 'ordinal_loss', False)
        no_class_weights = getattr(args, 'no_class_weights', False)

        # Resolve effective class weights
        effective_class_weights = None if no_class_weights else class_weights
        if no_class_weights:
            logger.info("Class weights DISABLED (--no_class_weights)")

        if use_ordinal_loss and config.DATA.NUM_CLASSES == 7:
            # Use soft ordinal cross-entropy for 7-class mRS prediction
            from src.losses.ordinal_loss import SoftOrdinalCrossEntropyLoss, sigma_from_coverage

            ordinal_sigma = getattr(args, 'ordinal_sigma', None)
            ordinal_coverage = getattr(args, 'ordinal_coverage', 0.80)

            criterion = SoftOrdinalCrossEntropyLoss(
                num_classes=config.DATA.NUM_CLASSES,
                sigma=ordinal_sigma,
                coverage=ordinal_coverage,
                class_weights=effective_class_weights.to(device) if effective_class_weights is not None else None
            )

            # Log the actual sigma being used
            actual_sigma = ordinal_sigma if ordinal_sigma else sigma_from_coverage(ordinal_coverage, 1)
            logger.info(f"Using SoftOrdinalCrossEntropyLoss for ordinal mRS prediction")
            logger.info(f"  Gaussian sigma: {actual_sigma:.4f} ({ordinal_coverage*100:.0f}% within ±1)")
            logger.info(f"  Class weights: {'disabled' if no_class_weights else 'enabled'}")
        else:
            effective_ce_weights = effective_class_weights.to(device) if effective_class_weights is not None else None
            criterion = nn.CrossEntropyLoss(weight=effective_ce_weights)
            logger.info(f"Using CrossEntropyLoss for {config.DATA.NUM_CLASSES} classes")

    else:
        criterion = nn.MSELoss()
        logger.info("Using MSELoss for regression")
    
    start_epoch = 0
    
    # ========================================================================
    # Training
    # ========================================================================
    logger.info("="*80)
    logger.info("Starting training...")
    logger.info("="*80)
    
    train_loss, best_model, best_classifier = trainer(
        config=config,
        model=model,  # Will be None if not using images
        classifier=classifier,
        text_encoder=text_encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizers=optimizers,
        schedulers=schedulers,
        criterion=criterion,
        use_image=use_image,
        use_tabular=use_tabular,
        use_text=use_text,
        start_epoch=start_epoch,
        max_epochs=max_epochs,
        val_every=val_every,
        logger=logger,
        device=device,
        wandb_run=wandb_run,
    )
    
    logger.info("="*80)
    logger.info(f"Training completed! Best validation loss: {train_loss:.4f}")
    logger.info("="*80)
    
    # ========================================================================
    # Testing
    # ========================================================================
    logger.info("Starting testing...")
    
    test_loss = tester(
        config=config,
        model=best_model,  # Will be None if not using images
        classifier=best_classifier,
        text_encoder=text_encoder,
        test_loader=test_loader,
        criterion=criterion,
        use_image=use_image,
        use_tabular=use_tabular,
        use_text=use_text,
        logger=logger,
        device=device,
        wandb_run=wandb_run,
    )
    
    logger.info("="*80)
    logger.info(f"Testing completed! Test loss: {test_loss:.4f}")
    logger.info("="*80)

    # Save val predictions using best model — used for fair ensemble weight fitting
    # (weights fit on val, applied to test — avoids test-set optimization)
    logger.info("Saving val predictions for ensemble weight fitting...")
    from torchmetrics import MetricCollection
    from torchmetrics.classification import MulticlassAccuracy, MulticlassAUROC, MulticlassAveragePrecision
    from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError
    if config.DATA.NUM_CLASSES != 1:
        _val_metrics = MetricCollection([
            MulticlassAccuracy(num_classes=config.DATA.NUM_CLASSES, average=None),
            MulticlassAUROC(num_classes=config.DATA.NUM_CLASSES, average=None),
            MulticlassAveragePrecision(num_classes=config.DATA.NUM_CLASSES, average=None),
        ]).to(device)
    else:
        _val_metrics = MetricCollection([MeanAbsoluteError(), MeanSquaredError()]).to(device)

    val_one_epoch(
        config=config,
        model=best_model,
        classifier=best_classifier,
        text_encoder=text_encoder,
        loader=val_loader,
        epoch=0,
        max_epoch=1,
        val_metric_collection=_val_metrics,
        criterion=criterion,
        use_image=use_image,
        use_tabular=use_tabular,
        use_text=use_text,
        logger=logger,
        device=device,
        use_amp=config.AMP_ENABLE,
        save_preds=True,
        save_suffix='_val_preds',
        scaler=torch.amp.GradScaler('cuda', enabled=config.AMP_ENABLE),
    )
    logger.info("Val predictions saved.")

    # Log final summary to wandb
    if wandb_run is not None and dist.get_rank() == 0:
        wandb_run.log({
            'final/best_val_loss': train_loss,
            'final/test_loss': test_loss,
        })
        
        # Create summary of modality configuration
        modality_summary = {
            'modality/image': use_image,
            'modality/tabular': use_tabular,
            'modality/text': use_text,
            'modality/image_dim': dim,
            'modality/tabular_dim': tabular_dim,
            'modality/text_dim': text_dim,
        }
        wandb_run.log(modality_summary)
    
    cleanup()


def init_seed(seed):
    random_seed = seed
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")
    
    args, config = parse_option()
    
    init_distributed_mode(args)
    
    seed = config.SEED + dist.get_rank()
    init_seed(seed)
    
    logger = create_logger(output_dir=config.LOG.OUTPUT_DIR, dist_rank=dist.get_rank(), name=config.LOG.FILENAME)

    if dist.get_rank() == 0:
        path = os.path.join(config.OUTPUT, f"{config.LOG.FILENAME}.json")
        with open(path, "w") as f:
            f.write(config.dump())
        logger.info(f"Full config saved to {path}")

    logger.info(config.dump())
    logger.info(json.dumps(vars(args)))

    if config.WANDB.WANDB_ENABLE and dist.get_rank() == 0:
        wandb_run = wandb.init(
            name=config.LOG.FILENAME,
            project=config.WANDB.PROJECT,
            config={
                "learning_rate": config.TRAIN.BASE_LR,
                "batch_size": config.DATA.BATCH_SIZE,
                "epochs": config.TRAIN.MAX_EPOCHS,
                "backbone": config.MODEL.NAME if args.use_image else "none",
                "use_image": args.use_image,
                "use_tabular": args.use_tabular,
                "use_text": args.use_text,
                "classifier": config.TRAIN.CLASSIFIER,
            },
            tags=[
                "multimodal",
                f"image_{args.use_image}",
                f"tabular_{args.use_tabular}",
                f"text_{args.use_text}",
            ]
        )
    else:
        wandb_run = None
    
    main(config, wandb_run)