import torch
import numpy as np

from monai import transforms

from typing import Tuple, List, Dict, Any, Union


class MultipleWindowScaleStack(transforms.MapTransform):
    def __init__(
        self,
        keys,
        window_sizes,
    ) -> None:
        transforms.MapTransform.__init__(self, keys)
        self.keys = keys
        self.window_sizes = window_sizes
        self.scale_transforms = [
            transforms.ScaleIntensityRange(
                a_min=l - w//2,
                a_max=l + w//2,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ) for l, w in window_sizes]
        
    def __call__(self, data):
        d = dict(data)
        image = torch.cat([t(d["image"]) for t in self.scale_transforms], dim=0)
        d['image'] = np.array(image)
        return d
    

def loading_transforms(roi: Tuple[int, int, int], in_channels: int) -> transforms.Compose:
    """
    Define loading transforms based on the number of input channels.

    Args:
        roi (Tuple[int, int, int]): Region of interest size.
        in_channels (int): Number of input channels.

    Returns:
        transforms.Compose: Composed transforms.
    """
    seq_len, roi_hw = roi[0], (roi[1], roi[2])

    if in_channels == 1:
        windowing_tran = transforms.ScaleIntensityRanged(
            keys=["image"],
            a_min=40 - 150,
            a_max=40 + 150,
            b_min=0.0,
            b_max=1.0,
            clip=True,
            allow_missing_keys=True,
        )
    elif in_channels == 3:
        window_sizes = [(40, 80), (80, 200), (600, 2800)]
        windowing_tran = MultipleWindowScaleStack(
            keys=["image"],
            window_sizes=window_sizes,
        )
    else:
        raise NotImplementedError(f"Channel size {in_channels} is not implemented.")

    # ========================================================================
    # ADD THIS HELPER FUNCTION HERE (before trans = ...)
    # ========================================================================
    def ensure_single_channel(image):
        """Ensure image is single-channel before windowing."""
        if image.shape[0] == 1:
            return image  # Already single channel
        elif image.shape[0] > 1:
            # Multi-phase scan - take first phase
            print(f"Warning: Multi-phase scan with {image.shape[0]} channels, using first phase")
            return image[0:1, :, :, :]  # Keep as [1, H, W, D]
        return image
    # ========================================================================

    trans = transforms.Compose([
        transforms.LoadImaged(
            keys=["image"],
            image_only=False,
            allow_missing_keys=True,
        ),
        transforms.EnsureChannelFirstd(
            keys=["image"],
            allow_missing_keys=True,
        ),
        # ========================================================================
        # ADD THIS LINE - converts multi-channel to single-channel
        # ========================================================================
        transforms.Lambdad(
            keys=["image"],
            func=ensure_single_channel,
            allow_missing_keys=True,
        ),
        # ========================================================================
        transforms.Orientationd(
            keys=["image"],
            axcodes="RAS",
            allow_missing_keys=True,
        ),
        transforms.Spacingd(
            keys=["image"],
            pixdim=(1.0, 1.0, 1.0),
            mode=3,
            allow_missing_keys=True,
        ),
        windowing_tran,  # This will now always get 1-channel, create 3-channel
        transforms.Resized(
            keys=["image"],
            spatial_size=roi,
            allow_missing_keys=True,
        ),
        transforms.CastToTyped(
            keys=["image"],
            dtype=np.float16,
            allow_missing_keys=True,
        ),
    ])

    return trans


def vit_transforms(config, mode='train'):
    # roi = config.MODEL.ROI
    # num_patches = config.VIT.NUM_PATCHES
    # patches_overlap = config.VIT.PATCHES_OVERLAP

    # Define transforms for image and segmentation
    if mode == 'train':
        trans = transforms.Compose(
            [
                transforms.CastToTyped(
                    keys=["image", "label"], 
                    dtype=np.float32,
                    allow_missing_keys=True,
                ),
                transforms.RandFlipd(
                    keys=["image", "label"], 
                    prob=0.1, 
                    spatial_axis=0,
                    allow_missing_keys=True,
                ),
                transforms.RandFlipd(
                    keys=["image", "label"], 
                    prob=0.1, 
                    spatial_axis=1,
                    allow_missing_keys=True,
                ),
                transforms.RandFlipd(
                    keys=["image", "label"], 
                    prob=0.1, 
                    spatial_axis=2,
                    allow_missing_keys=True,
                ),
                transforms.RandShiftIntensityd(
                    keys=["image", "label"], 
                    offsets=0.1, 
                    prob=0.5,
                    allow_missing_keys=True,
                ),
                transforms.ToTensord(
                    keys=["image", "label"],
                    allow_missing_keys=True,
                ),
            ]
        )
    elif mode == 'val' or mode == 'test':
        trans = transforms.Compose(
            [
                transforms.CastToTyped(
                    keys=["image", "label"], 
                    dtype=np.float32,
                    allow_missing_keys=True,
                ),
                transforms.ToTensord(
                    keys=["image", "label"],
                    allow_missing_keys=True,
                ),
            ]
        )
    else:
        raise NotImplementedError(f"{mode} mode not implemented.")
    
    return trans


def extract_transforms(config, mode='train'):
    roi = config.MODEL.ROI
    # num_patches = config.RESNET.NUM_PATCHES
    # patches_overlap = config.RESNET.PATCHES_OVERLAP
    
    # Define transforms for image and segmentation
    if mode == 'test':
        window_sizes = [(40, 80), (80, 200), (600, 2800)]
        trans = transforms.Compose(
            [
                # transforms.LoadImaged(
                #     keys=["image", "label"],
                #     image_only=False,
                #     allow_missing_keys=True,
                # ),
                # transforms.EnsureChannelFirstd(
                #     keys=["image", "label"],
                #     allow_missing_keys=True,
                # ),
                # transforms.Orientationd(
                #     keys=["image", "label"],
                #     axcodes="RAS",
                #     allow_missing_keys=True,
                # ),
                # transforms.Spacingd(
                #     keys=["image", "label"],
                #     pixdim=(1.0, 1.0, 1.0),
                #     mode=3,
                #     allow_missing_keys=True,
                # ),
                # transforms.CropForegroundd(
                #     keys=["image", "label"],
                #     source_key="image",
                #     allow_smaller=False,
                #     allow_missing_keys=True,
                # ),
                # MultipleWindowScaleStack(
                #     keys=["image", "label"], 
                #     window_sizes=window_sizes,
                # ),
                # transforms.ResizeWithPadOrCropd(
                #     keys=["image", "label"],
                #     spatial_size=(224, 224, 224),
                #     mode="constant",
                #     allow_missing_keys=True,
                # ),
                # transforms.Resized(
                #     keys=["image", "label"],
                #     spatial_size=(roi[0], roi[1], roi[2]),
                #     allow_missing_keys=True,
                # ),
                # transforms.CastToTyped(
                #     keys=["image", "label"], 
                #     dtype=np.float16,
                #     allow_missing_keys=True,
                # ),
                transforms.CastToTyped(
                    keys=["image", "label"], 
                    dtype=np.float32,
                    allow_missing_keys=True,
                ),
                transforms.ToTensord(
                    keys=["image", "label"],
                    allow_missing_keys=True,
                ),
            ]
        )
    else:
        raise NotImplementedError(f"{mode} mode not implemented.")
    
    return trans