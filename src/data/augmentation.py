import torch
import random

import torch.nn.functional as F

import numpy as np
from typing import Union, List, Tuple

from monai import transforms
from monai.transforms.compose import RandomizableTransform, MapTransform


class TwoWaysTransform(RandomizableTransform, MapTransform):
    def __init__(
        self,
        keys,
        augmentation1,
        augmentation2,
        prob: float=1.0,
    ) -> None:
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self, prob)
        self.keys = keys
        
        self.augmentation1 = augmentation1
        self.augmentation2 = augmentation2
        
    def __call__(self, data):
        d = dict(data)
        
        # two-ways augmentation
        d1 = self.augmentation1(d)
        d2 = self.augmentation2(d)

        # load data
        image = d["image"]
        image = np.array(image)
        # remove original image
        del d['image']
        # reassign transformed images
        d['image1'] = d1['image']
        d['image2'] = d2['image']
        
        return d
    
    
class CheckDict(RandomizableTransform, MapTransform):
    """
    Customized Cropping with Forground Oversampling. A random foreground object will be first
    selected and then shift on all directions based on given shift values. The ratio of performing
    random cropping and this customized cropping is controlled by a given probability

    """

    def __init__(
        self,
        keys,
    ) -> None:
        MapTransform.__init__(self, keys)
        self.keys = keys
        
    def __call__(self, data):
        d = dict(data)
        
        print(f"filename_or_obj: {d['image_meta_dict']['filename_or_obj']}, shape: {d['image'].shape}")
        
        return d