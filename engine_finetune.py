import math
import time
import sys
import copy
import pickle
import os
import inspect

from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassAUROC, MulticlassAveragePrecision
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError

import torch
import torch.nn.functional as F
import torch.distributed as dist

from src.utils.misc import all_reduce_mean, plot_regression, \
    plot_pr_curve, save_checkpoint, MetricLogger
from src.losses.ordinal_loss import coral_logits_to_class_probs, compute_ordinal_metrics, SIGMA_80_WITHIN_1

def train_one_epoch(
    config,
    model,
    classifier,
    text_encoder,
    loader,
    optimizers,
    schedulers,
    criterion,
    epoch,
    max_epoch,
    train_metric_collection,
    use_image,
    use_tabular,
    use_text,
    logger=None,
    device=None,
    use_amp=False,
    scaler=None,
    wandb_run=None,
):
    # Only set model to train if it exists
    if model is not None:
        model.train()
    classifier.train()
    
    metric_logger = MetricLogger(delimiter="  ", logger=logger)
    all_logits, all_targets = [], []
    
    for idx, batch_data in enumerate(loader):
        if batch_data is None:
            continue
            
        for optimizer in optimizers:
            optimizer.zero_grad()
        
        data, target, attrs, text_emb, _ = batch_data
        data, target = data.to(device), target.to(device)
        
        if attrs is not None:
            attrs = attrs.to(device)
        if text_emb is not None:
            text_emb = text_emb.to(device)
        
        batch_size = data.shape[0]
        
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.float16):
            # Always prepare tabular/text as float32 first — needed before the ViT
            # call for vit_intermediate (token injection), and harmless otherwise.
            tabular_features = attrs.float() if (use_tabular and attrs is not None) else None
            text_features = text_emb.float() if (use_text and text_emb is not None) else None

            # Extract image features
            img_features = None
            if use_image and model is not None:
                if config.MODEL.NAME == 'vit_intermediate':
                    cross_modal_tokens = classifier.project_cross_modal_tokens(
                        tabular_features, text_features
                    )
                    out, _ = model(data, cross_modal_tokens=cross_modal_tokens,
                                   injection_layer=config.TRAIN.INJECTION_LAYER)
                else:
                    out, _ = model(data)
                img_features = out[:, 0, :]
                # Re-cast tabular/text to match img_features dtype under AMP
                if tabular_features is not None:
                    tabular_features = tabular_features.to(img_features.dtype)
                if text_features is not None:
                    text_features = text_features.to(img_features.dtype)

            # Forward through classifier
            logits = classifier(
                img_features=img_features,
                tabular_features=tabular_features,
                text_features=text_features
            )
            
            # Prepare targets
            if config.DATA.NUM_CLASSES == 1:
                target = target.float().reshape(batch_size, 1)
            else:
                target = target.long()
            
            loss = criterion(logits, target)
        
        # Metrics
        if config.DATA.NUM_CLASSES != 1:
            all_logits.append(F.softmax(logits, dim=1).clone().detach().cpu())
            all_targets.append(target.clone().detach().cpu())
        else:
            all_logits.append(logits.clone().detach().cpu())
            all_targets.append(target.clone().detach().cpu())
            
        # Backward pass
        scaler.scale(loss).backward()
        
        for optimizer in optimizers:
            scaler.unscale_(optimizer)
        
        # Gradient clipping
        if config.TRAIN.GRAD_CLIP:
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), config.TRAIN.GRAD_CLIP)
            if model is not None and not config.TRAIN.LOCK:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.TRAIN.GRAD_CLIP)
        
        for optimizer in optimizers:
            scaler.step(optimizer)
            
        scaler.update()
        
        for scheduler in schedulers:
            scheduler.step()
            
        torch.cuda.synchronize()
        loss_value = all_reduce_mean(loss)
        
        if not math.isfinite(loss_value):
            logger.info(f"Loss is {loss_value}, stopping training")
            sys.exit(1)
        
        metric_logger.update(loss=loss_value)
        lr = optimizers[0].param_groups[0]["lr"]
        metric_logger.update(lr=lr)
        
        logger.info(f"Epoch {epoch+1}/{max_epoch} [{idx+1}/{len(loader)}]  Loss: {loss_value:.4f}")
        if wandb_run is not None and dist.get_rank() == 0:
            wandb_run.log({'Training Loss': float(loss_value), 'Training lr': lr})

    all_logits = torch.cat(all_logits, dim=0).to(device)
    all_targets = torch.cat(all_targets, dim=0).to(device)
    train_metric_collection(all_logits, all_targets.long())
    
    metric_logger.synchronize_between_processes()
    logger.info(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def val_one_epoch(
    config,
    model,
    classifier,
    text_encoder,
    loader,
    epoch,
    max_epoch,
    val_metric_collection,
    criterion,
    use_image,
    use_tabular,
    use_text,
    logger=None,
    device=None,
    use_amp=False,
    save_preds=False,
    save_suffix='_preds',
    scaler=None,
):
    all_preds, all_targets = [], []
    fnames = []
    
    model_name = config.MODEL.NAME
    fusion_model = config.TRAIN.CLASSIFIER
    
    # Only set model to eval if it exists
    if model is not None:
        model.eval()
    classifier.eval()
    if text_encoder is not None:
        text_encoder.eval()
    
    metric_logger = MetricLogger(delimiter="  ", logger=logger)
    
    all_logits = torch.tensor([]).to(device)
    
    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            if batch_data is None:
                logger.info(f"Skipping None batch at index {idx}")
                continue
            
            # Unpack batch
            data, target, attrs, text_emb, fname = batch_data
            data, target = data.to(device), target.to(device)
            
            if attrs is not None:
                attrs = attrs.to(device)
            if text_emb is not None:
                text_emb = text_emb.to(device)
            
            batch_size = data.shape[0]
            
            with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.float16):
                if save_preds:
                    fnames += fname

                # Always prepare tabular/text as float32 first — needed before the ViT
                # call for vit_intermediate (token injection), and harmless otherwise.
                tabular_features = attrs.float() if (use_tabular and attrs is not None) else None
                text_features = text_emb.float() if (use_text and text_emb is not None) else None

                # Extract image features
                img_features = None
                if use_image and model is not None:
                    if model_name == 'vit':
                        if fusion_model == 'linear':
                            out, _ = model(data)
                        elif fusion_model == 'cross_attn':
                            _, out = model(data)
                        else:
                            raise NotImplementedError(f"Unknown fusion model: {fusion_model}")
                        if fusion_model == 'linear':
                            img_features = out[:, 0, :]
                        elif fusion_model == 'cross_attn':
                            img_features = out[-1][:, 1:, :]
                    elif model_name == 'vit_intermediate':
                        cross_modal_tokens = classifier.project_cross_modal_tokens(
                            tabular_features, text_features
                        )
                        out, _ = model(data, cross_modal_tokens=cross_modal_tokens,
                                       injection_layer=config.TRAIN.INJECTION_LAYER)
                        img_features = out[:, 0, :]
                    else:
                        raise NotImplementedError(f"Unknown model: {model_name}")

                    # Re-cast tabular/text to match img_features dtype under AMP
                    if img_features is not None:
                        if tabular_features is not None:
                            tabular_features = tabular_features.to(img_features.dtype)
                        if text_features is not None:
                            text_features = text_features.to(img_features.dtype)
                
                # Fusion classifier
                logits = classifier(
                    img_features=img_features,
                    tabular_features=tabular_features,
                    text_features=text_features
                )

                if config.DATA.NUM_CLASSES == 1:
                    target = target.float().reshape(batch_size, 1)
                else:
                    if target.dtype != torch.long:
                        target = target.long()
                        
                loss = criterion(logits, target)
                all_preds.append(logits.detach().cpu())
                all_targets.append(target.detach().cpu())
            
            torch.cuda.synchronize()
            
            # Metrics
# Metrics
            if config.DATA.NUM_CLASSES != 1:
                all_logits = torch.cat((all_logits, F.softmax(logits, dim=1).clone().detach()), dim=0)
            else:
                all_logits = torch.cat((all_logits, logits.clone().detach()), dim=0)
            
            loss_value = all_reduce_mean(loss)
            
            metric_logger.update(loss=loss_value)
            logger.info(f"Epoch {epoch+1}/{max_epoch} [{idx+1}/{len(loader)}]  Loss: {loss_value:.4f}")

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    
    percent = config.PERCENT
    
    # Save predictions
    if save_preds:
        use_coral = config.TRAIN.USE_CORAL if hasattr(config.TRAIN, 'USE_CORAL') else False
        
        if use_coral:
            preds_probs = coral_logits_to_class_probs(all_preds.float())
        else:
            preds_probs = F.softmax(all_preds.float(), dim=1)
        
        if config.DATA.NUM_CLASSES > 2:
            preds_to_save = preds_probs.numpy()
        else:
            preds_to_save = preds_probs[:, 1].numpy()

        save_dict = {
            'fnames': fnames,
            'preds': preds_to_save,
            'targets': all_targets.numpy()
        }

        # Compute ordinal metrics for 7-class mRS prediction
        if config.DATA.NUM_CLASSES == 7:
            ordinal_metrics = compute_ordinal_metrics(
                preds_probs,
                all_targets.long(),
                sigma=SIGMA_80_WITHIN_1
            )
            save_dict['ordinal_metrics'] = ordinal_metrics

            print(f"\n{'='*50}")
            print("ORDINAL METRICS (mRS 0-6)")
            print(f"{'='*50}")
            print(f"  Earth Mover's Distance: {ordinal_metrics['emd_mean']:.4f} ± {ordinal_metrics['emd_std']:.4f}")
            print(f"  Expected Value Error:   {ordinal_metrics['expected_error_mean']:.4f} ± {ordinal_metrics['expected_error_std']:.4f}")
            print(f"  KL Divergence:          {ordinal_metrics['kl_div_mean']:.4f}")
            print(f"  Accuracy:               {ordinal_metrics['accuracy']*100:.1f}%")
            print(f"  Within-1 Accuracy:      {ordinal_metrics['within_1_accuracy']*100:.1f}%")
            print(f"{'='*50}\n")

        save_path = f'../preds_pkl/{percent}{save_suffix}.pkl'
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(save_dict, f)
        print(f"Saved predictions to {save_path}")

    val_metric_collection(all_logits, all_targets.to(device).long())
    
    metric_logger.synchronize_between_processes()
    logger.info(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def trainer(
    config,
    model,
    classifier,
    text_encoder,
    train_loader,
    val_loader,
    optimizers,
    schedulers,
    criterion,
    use_image,      
    use_tabular,  
    use_text,
    start_epoch=0,
    max_epochs=100,
    val_every=10,
    logger=None,
    device=None,
    wandb_run=None,
):
        # Directory to save in
    save_dir = getattr(config.MODEL, "DIR", "model_saved")
    if not save_dir:
        save_dir = "model_saved"

    # 1) Try config.MODEL.SAVE_NAME (from CLI --opts) if present
    base_save_name = getattr(config.MODEL, "SAVE_NAME", "")

    if not base_save_name:
        # 2) Try to derive from config.FILENAME if your config uses it
        if hasattr(config, "FILENAME") and config.FILENAME:
            base_save_name = config.FILENAME
            if not base_save_name.endswith(".pt"):
                base_save_name += ".pt"
        else:
            # 3) Derive from config.PERCENT in the pattern:
            #    stroke_${label}_${modality_label}_s${seed}_${postfix}.pt
            percent = getattr(config, "PERCENT", "")
            if percent:
                # percent looks like: job/thick_job_stroke_${label}_${modality_label}_s${seed}_${postfix}
                tail = percent.split("/")[-1]
                if "stroke_" in tail:
                    tail_after_stroke = tail.split("stroke_")[-1]
                    base_save_name = f"stroke_{tail_after_stroke}.pt"
                else:
                    # Fallback if the format ever changes
                    model_tag = getattr(config.MODEL, "NAME", "model")
                    base_save_name = f"{model_tag}_best.pt"
            else:
                # Ultimate fallback: just model name
                model_tag = getattr(config.MODEL, "NAME", "model")
                base_save_name = f"{model_tag}_best.pt"

    logger.info(f"[trainer] Using save_dir={save_dir}, base_save_name={base_save_name}")
    
    best_classifier = copy.deepcopy(classifier)
    # Only copy model if it exists and is not locked
    if model is not None and not config.TRAIN.LOCK:
        best_model = copy.deepcopy(model)
    else:
        best_model = model
        
    use_amp = config.AMP_ENABLE
    
    val_auroc_max = -1
    val_losses = []
    
    if config.DATA.NUM_CLASSES != 1:
        train_metric_collection = MetricCollection([
            MulticlassAccuracy(num_classes=config.DATA.NUM_CLASSES, average=None),
            MulticlassAUROC(num_classes=config.DATA.NUM_CLASSES, average=None),
            MulticlassAveragePrecision(num_classes=config.DATA.NUM_CLASSES, average=None),
        ]).to(device)
        
        val_metric_collection = MetricCollection([
            MulticlassAccuracy(num_classes=config.DATA.NUM_CLASSES, average=None),
            MulticlassAUROC(num_classes=config.DATA.NUM_CLASSES, average=None),
            MulticlassAveragePrecision(num_classes=config.DATA.NUM_CLASSES, average=None),
        ]).to(device)
    else:
        train_metric_collection = MetricCollection([
            MeanAbsoluteError(),
            MeanSquaredError(),
        ]).to(device)
        
        val_metric_collection = MetricCollection([
            MeanAbsoluteError(),
            MeanSquaredError(),
        ]).to(device)
    
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    
    for epoch in range(start_epoch, max_epochs):
        logger.info(f"Epoch: {epoch+1}")
        epoch_time = time.time()
        
        train_stats = train_one_epoch(
            config,
            model,
            classifier,
            text_encoder,  
            train_loader,
            optimizers,
            schedulers,
            criterion,
            epoch,
            max_epochs,
            train_metric_collection,
            use_image,
            use_tabular,
            use_text,
            logger=logger,
            device=device,
            use_amp=use_amp,
            scaler=scaler,
            wandb_run=wandb_run,
        )
        logger.info(
            f"Final training  {epoch+1}/{max_epochs}, loss: {train_stats['loss']}, "
            f"time {time.time() - epoch_time}s"
        )
        
        metric_out = train_metric_collection.compute()
        
        if config.DATA.NUM_CLASSES != 1:
            acc_out = metric_out["MulticlassAccuracy"].detach().cpu().numpy()
            auroc_out = metric_out["MulticlassAUROC"].detach().cpu().numpy()
            auprc_out = metric_out["MulticlassAveragePrecision"].detach().cpu().numpy()
            logger.info(f"MulticlassAccuracy: {acc_out}, MulticlassAUROC:{auroc_out}, MulticlassAUPRC:{auprc_out}")
        else:
            mae_out = metric_out["MeanAbsoluteError"].detach().cpu().numpy()
            mse_out = metric_out["MeanSquaredError"].detach().cpu().numpy()
            logger.info(f"MeanAbsoluteError: {mae_out}, MeanSquaredError:{mse_out}")
            
        train_metric_collection.reset()

        if (epoch + 1) % val_every == 0 and (val_every == 1 or epoch != 0):
            epoch_time = time.time()
            val_stats = val_one_epoch(
                config,
                model,
                classifier,
                text_encoder,
                val_loader,
                epoch,
                max_epochs,
                val_metric_collection,
                criterion,
                use_image,
                use_tabular,
                use_text,
                logger=logger,
                device=device,
                use_amp=use_amp,
                scaler=scaler,
            )
            
            logger.info(
                f"Final validation {epoch+1}/{max_epochs} "
                f"loss: {val_stats['loss']}, time {time.time() - epoch_time}s"
            )
            metric_out = val_metric_collection.compute()
            
            if config.DATA.NUM_CLASSES != 1:
                acc_tensor = metric_out["MulticlassAccuracy"]
                auroc_tensor = metric_out["MulticlassAUROC"]
                auprc_tensor = metric_out["MulticlassAveragePrecision"]

                val_auroc = torch.mean(auroc_tensor).item()
                val_auprc = torch.mean(auprc_tensor).item()

                acc_out = acc_tensor.detach().cpu().numpy()
                auroc_out_log = auroc_tensor.detach().cpu().numpy()
                auprc_out_log = auprc_tensor.detach().cpu().numpy()
                logger.info(f"MulticlassAccuracy: {acc_out}, MulticlassAUROC:{auroc_out_log}, MulticlassAUPRC:{auprc_out_log}")
            else:
                mae_out = metric_out["MeanAbsoluteError"].detach().cpu().numpy()
                mse_out = metric_out["MeanSquaredError"].detach().cpu().numpy()
                logger.info(f"MeanAbsoluteError: {mae_out}, MeanSquaredError:{mse_out}")
                val_auroc = -mae_out
                
            val_metric_collection.reset()
            
            if wandb_run is not None and dist.get_rank() == 0:
                wandb_run.log({
                    'Validation Loss': float(val_stats['loss']), 
                    'Validation AUROC': val_auroc, 
                    'Validation AUPRC': val_auprc
                })
            
            val_losses.append(val_stats['loss'])
            
            if val_auroc > val_auroc_max:
                logger.info(f"new best AUROC ({val_auroc_max:.4f} --> {val_auroc:.4f}). ")
                val_auroc_max = val_auroc

                if dist.get_rank() == 0:
                    # Build final filenames for this run
                    model_save_name = base_save_name  # e.g. stroke_@90daymRSScore_image_text_tab_s42_mm_linear.pt
                    base_root = os.path.splitext(base_save_name)[0]
                    classifier_save_name = base_root + "_classifier.pt"

                    logger.info(
                        f"Saving best checkpoints to DIR={save_dir}, "
                        f"MODEL={model_save_name}, CLASSIFIER={classifier_save_name}"
                    )

                    # Make sure the directory exists (also handled by save_checkpoint, but cheap)
                    os.makedirs(save_dir, exist_ok=True)

                    # Save model (if present)
                    if model is not None:
                        save_checkpoint(
                            model, None, epoch, optimizers[0], schedulers[0],
                            best_loss=val_auroc,
                            dir_add=save_dir,
                            filename=model_save_name,
                            logger=logger,
                        )

                    # Save classifier
                    save_checkpoint(
                        classifier, None, epoch, optimizers[0], schedulers[0],
                        best_loss=val_auroc,
                        dir_add=save_dir,
                        filename=classifier_save_name,
                        logger=logger,
                    )

                best_classifier = copy.deepcopy(classifier)
                if model is not None and not config.TRAIN.LOCK:
                    best_model = copy.deepcopy(model)


                
    logger.info(f"Training Finished!, Best AUROC: {val_auroc_max}")
    
    return val_auroc_max, best_model, best_classifier


def tester(
    config,
    model,
    classifier,
    text_encoder,
    test_loader,
    criterion,
    use_image,
    use_tabular,
    use_text,
    logger=None,
    device=None,
    wandb_run=None,
):
    epoch_time = time.time()
    
    use_amp = config.AMP_ENABLE
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    if config.DATA.NUM_CLASSES != 1:
        test_metric_collection = MetricCollection([
            MulticlassAccuracy(num_classes=config.DATA.NUM_CLASSES, average=None),
            MulticlassAUROC(num_classes=config.DATA.NUM_CLASSES, average=None),
            MulticlassAveragePrecision(num_classes=config.DATA.NUM_CLASSES, average=None),
        ]).to(device)
    else:
        test_metric_collection = MetricCollection([
            MeanAbsoluteError(),
            MeanSquaredError(),
        ]).to(device)

    epoch, max_epoch = 0, 1

    test_stats = val_one_epoch(
        config,
        model,
        classifier,
        text_encoder,
        test_loader,
        epoch,
        max_epoch,
        test_metric_collection,
        criterion,
        use_image,
        use_tabular,
        use_text,
        logger=logger,
        device=device,
        use_amp=use_amp,
        save_preds=True,
        scaler=scaler,
    )
    
    logger.info(f"Final test loss: {test_stats['loss']}, time {time.time() - epoch_time}s")
    
    metric_out = test_metric_collection.compute()
    
    if config.DATA.NUM_CLASSES != 1:
        acc_out = metric_out["MulticlassAccuracy"].detach().cpu().numpy()
        auroc_out = metric_out["MulticlassAUROC"].detach().cpu().numpy()
        auprc_out = metric_out["MulticlassAveragePrecision"].detach().cpu().numpy()
        logger.info(f"MulticlassAccuracy: {acc_out}, MulticlassAUROC:{auroc_out}, MulticlassAUPRC:{auprc_out}")
    else:
        mae_out = metric_out["MeanAbsoluteError"].detach().cpu().numpy()
        mse_out = metric_out["MeanSquaredError"].detatch().cpu().numpy()
        logger.info(f"MeanAbsoluteError: {mae_out}, MeanSquaredError:{mse_out}")
        
    test_metric_collection.reset()

    if wandb_run is not None and dist.get_rank() == 0:
        wandb_run.log({'Test Loss': test_stats['loss']})

    return test_stats['loss']