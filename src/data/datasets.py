import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from monai import data
from monai.utils.type_conversion import convert_data_type

import torch
import torch.distributed as dist
from torch.utils.data import Dataset

from src.utils.misc import create_dataset
from src.data.transforms import loading_transforms


def custom_collate_fn(batch):
    """Filter out None items and collate."""
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)


class FinetuneDataset(Dataset):
    def __init__(
        self, 
        config, 
        files, 
        attrs_dict, 
        label_dict, 
        text_dict=None,
        text_dim=3072,
        data_augmentation=None, 
        cache_dir=None
    ):
        # model parameters
        self.roi = config.MODEL.ROI
        self.in_channels = config.MODEL.IN_CHANS
        
        # dataset parameters
        self.files = files
        self.cache_dir = cache_dir
        self.attrs_dict = attrs_dict
        self.label_dict = label_dict
        self.text_dict = text_dict
        self.text_dim = text_dim
        self.data_augmentation = data_augmentation
        self.load = loading_transforms(self.roi, self.in_channels)
        
        # CHANGED: Use PersistentDataset instead of CacheDataset
        if cache_dir is not None:
            self.cache_dataset = data.PersistentDataset(
                data=files,
                transform=self.load,
                cache_dir=cache_dir,  # Saves to disk
            )
        else:
            # Fallback to no caching for train (faster startup)
            self.cache_dataset = data.Dataset(
                data=files,
                transform=self.load,
            )

        #self.cache_dataset = data.CacheDataset(
            #data=files,
            #transform=self.load,
            #cache_rate=1.0,
            #num_workers=4,
        #)
        
        # Placeholder tensor for error handling
        self.placeholder_image = convert_data_type(
            torch.zeros(self.in_channels, *self.roi, dtype=torch.float16), 
            output_type=data.MetaTensor
        )[0]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        try:
            item = self.cache_dataset.__getitem__(idx)
            fname = item['image_meta_dict']['filename_or_obj']
            
            # Get tabular attributes
            attrs = None
            if self.attrs_dict is not None:
                if fname not in self.attrs_dict:
                    print(f"ERROR at index {idx}: fname '{fname}' not in attrs_dict")
                    return None
                attrs = self.attrs_dict[fname]
                attrs = torch.from_numpy(attrs).float()
            
            # Get text embeddings (NOW PRE-COMPUTED)
            text_emb = None
            if self.text_dict is not None:
                if fname not in self.text_dict:
                    print(f"WARNING at index {idx}: fname '{fname}' not in text_dict")
                    text_emb = torch.zeros(self.text_dim)  # Zero embedding
                else:
                    text_emb = self.text_dict[fname]
                    text_emb = torch.from_numpy(text_emb).float()
            
            # Get label
            if self.label_dict is not None:
                if fname not in self.label_dict:
                    print(f"ERROR at index {idx}: fname '{fname}' not in label_dict")
                    return None
                label = self.label_dict[fname]
            else:
                label = 0
            
            # Apply augmentation
            if self.data_augmentation:
                item = self.data_augmentation(item)
            
            # Return: image, label, attrs, text_embedding, fname
            return item['image'], label, attrs, text_emb, fname
            
        except Exception as e:
            print(f"ERROR loading index {idx}: {e}")
            import traceback
            traceback.print_exc()
            return None

def get_finetune_dataloaders(config, augs=[]):
    """
    Create train/val/test dataloaders with optional text support.
    """
    if config.DATA.DATASET == 'stroke':
        class_mapping = {
            "DCModifiedRankinScaleatDischargeTotal": 9,
            "PoorDCmRS02v36": 10,
            "@90daymRSScore": 9,
            "Poor@90dmRS02v36": 10
        }
    else:
        raise ValueError(f"Unrecognized dataset: {config.DATA.DATASET}")
    
    label_col = config.TRAIN.LABEL_NAME

    if label_col in class_mapping.keys():
        label_col = label_col
    else:
        label_col = None
    
    imtrans, imvals, imtests = augs[0], augs[1], augs[2]
    
    class_weights = None
    batch_size = config.DATA.BATCH_SIZE
    num_classes = config.DATA.NUM_CLASSES
    
    # Load and filter CSV
    print(f"Loading CSV from: {config.DATA.CSV_PATH}")
    df = pd.read_csv(config.DATA.CSV_PATH)
    print(f"Total rows in CSV: {len(df)}")
    
    # Filter out rows with missing labels
    if label_col is not None:
        df = df.dropna(subset=[label_col]).reset_index(drop=True)
        print(f"Rows after filtering for {label_col}: {len(df)}")
    
    # Map Sex to numeric
    if "Sex" in df.columns:
        df["Sex"] = df["Sex"].map({"Female": 0, "Male": 1}).astype(np.float64)
    
    # Map Race to numeric
    if "Race combined" in df.columns:
        race_mapping = {race: idx for idx, race in enumerate(df["Race combined"].dropna().unique())}
        df["Race combined"] = df["Race combined"].map(race_mapping).astype(np.float64)
        print(f"Race mapping: {race_mapping}")
    
    # Split by fold indices
    train_indices = config.DATA.TRAIN_SPLIT_IDX
    val_indices = config.DATA.VAL_SPLIT_IDX
    test_indices = config.DATA.TEST_SPLIT_IDX
    
    df_train = df[df['split'].isin(train_indices)].reset_index(drop=True)
    df_val = df[df['split'].isin(val_indices)].reset_index(drop=True)
    df_test = df[df['split'].isin(test_indices)].reset_index(drop=True)
    
    print(f"Train samples: {len(df_train)}")
    print(f"Val samples: {len(df_val)}")
    print(f"Test samples: {len(df_test)}")
    
    # Create image path lists
    img_train = list(df_train['img_path'])
    img_val = list(df_val['img_path'])
    img_test = list(df_test['img_path'])

    # ========================================================================
    # Extract text (H&P notes) if enabled
    # ========================================================================
    if config.MODEL.USE_TEXT:
        precomputed_path = config.DATA.TEXT_EMBEDDINGS_PATH
        
        if os.path.exists(precomputed_path):
            print(f"Loading pre-computed text embeddings from {precomputed_path}")
            import pickle
            with open(precomputed_path, 'rb') as f:
                all_text_embeddings = pickle.load(f)
            
            print(f"Loaded {len(all_text_embeddings)} pre-computed embeddings")
            
            # Auto-detect text dimension
            first_key = list(all_text_embeddings.keys())[0]
            text_dim = all_text_embeddings[first_key].shape[0]
            print(f"Auto-detected text dimension: {text_dim}")
            
            # Filter by split and convert to numpy
            train_text_dict = {}
            val_text_dict = {}
            test_text_dict = {}
            
            for path in img_train:
                if path in all_text_embeddings:
                    train_text_dict[path] = all_text_embeddings[path].float().numpy()
                else:
                    print(f"WARNING: No embedding for {path}, using zeros")
                    train_text_dict[path] = torch.zeros(text_dim).numpy()
            
            for path in img_val:
                if path in all_text_embeddings:
                    val_text_dict[path] = all_text_embeddings[path].float().numpy()
                else:
                    val_text_dict[path] = torch.zeros(text_dim).numpy()
            
            for path in img_test:
                if path in all_text_embeddings:
                    test_text_dict[path] = all_text_embeddings[path].float().numpy()
                else:
                    test_text_dict[path] = torch.zeros(text_dim).numpy()
            
            print(f"Text embeddings ready:")
            print(f"  Train: {len(train_text_dict)}")
            print(f"  Val: {len(val_text_dict)}")
            print(f"  Test: {len(test_text_dict)}")
            
        else:
            raise FileNotFoundError(
                f"Pre-computed embeddings not found at {precomputed_path}\n"
                f"Run: CUDA_VISIBLE_DEVICES=0 python precompute_text_embeddings.py"
            )
    else:
        train_text_dict = None
        val_text_dict = None
        test_text_dict = None
        text_dim = 0
        print("Text encoding disabled")

    # ========================================================================
    # Extract TabPFN features
    # ========================================================================
    demo_cols = config.DATA.DEMO_COLS
    history_cols = config.DATA.HISTORY_COLS
    rx_cols = config.DATA.RX_COLS
    combined_cols = (demo_cols or []) + (history_cols or []) + (rx_cols or [])
    
    print(f"Extracting TabPFN features for {len(combined_cols)} columns...")
    print(f"Columns: {combined_cols[:5]}... (showing first 5)")
    
    train_embeddings, val_embeddings, test_embeddings = \
        extract_tabpfn_features(df_train, df_val, df_test, combined_cols, label_col)
    
    # Create attribute dictionaries
    if len(combined_cols) > 0:
        train_attrs_dict = {path: emb for path, emb in zip(img_train, train_embeddings)}
        val_attrs_dict = {path: emb for path, emb in zip(img_val, val_embeddings)}
        test_attrs_dict = {path: emb for path, emb in zip(img_test, test_embeddings)}
        print(f"Created attrs_dict with {len(train_attrs_dict)} train, {len(val_attrs_dict)} val, {len(test_attrs_dict)} test embeddings")
    else:
        train_attrs_dict, val_attrs_dict, test_attrs_dict = None, None, None

    # ========================================================================
    # Create dataset file lists
    # ========================================================================
    train_files = create_dataset(img_train, None)
    val_files = create_dataset(img_val, None)
    test_files = create_dataset(img_test, None)

    # ========================================================================
    # Create labels and calculate weights
    # ========================================================================
    if label_col is not None:
        label_train = list(df_train[label_col])
        label_val = list(df_val[label_col])
        label_test = list(df_test[label_col])
    
        # Calculate class weights
        if num_classes > 1:
            class_counts = np.bincount(label_train, minlength=num_classes)
            total_samples = sum(class_counts)
            weights = total_samples / (num_classes * class_counts + 1e-6)
            weights = np.sqrt(weights)
            class_weights = torch.tensor(weights, dtype=torch.float)
            print(f"Class counts: {class_counts}")
            print(f"Calculated weights: {class_weights}")

        # Create label dictionaries
        train_label_dict = {path: label for path, label in zip(img_train, label_train)}
        val_label_dict = {path: label for path, label in zip(img_val, label_val)}
        test_label_dict = {path: label for path, label in zip(img_test, label_test)}
        print(f"Created label_dict with {len(train_label_dict)} train, {len(val_label_dict)} val, {len(test_label_dict)} test labels")
    else:
        train_label_dict, val_label_dict, test_label_dict = None, None, None

    # ========================================================================
    # Setup cache directories for PersistentDataset
    # ========================================================================
    base_cache_dir = config.DATA.CACHE_DIR
    label_cache_dir = os.path.join(base_cache_dir, label_col.replace("/", "_").replace("@", "at"))
    
    # Separate cache dirs for train/val/test
    train_cache_dir = os.path.join(label_cache_dir, 'train')
    val_cache_dir = os.path.join(label_cache_dir, 'val')
    test_cache_dir = os.path.join(label_cache_dir, 'test')
    
    os.makedirs(train_cache_dir, exist_ok=True)
    os.makedirs(val_cache_dir, exist_ok=True)
    os.makedirs(test_cache_dir, exist_ok=True)
    
    print(f"Using cache directories:")
    print(f"  Train: {train_cache_dir}")
    print(f"  Val: {val_cache_dir}")
    print(f"  Test: {test_cache_dir}")

    # ========================================================================
    # Distributed Samplers
    # ========================================================================
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()
    
    # ========================================================================
    # Create Train Dataset with PersistentDataset (disk cache)
    # ========================================================================
    print("Creating training dataset...")
    train_ds = FinetuneDataset(
        config=config, 
        files=train_files, 
        attrs_dict=train_attrs_dict,
        label_dict=train_label_dict,
        text_dict=train_text_dict,
        text_dim=text_dim,  # Pass text dimension
        data_augmentation=imtrans,
        cache_dir=train_cache_dir,  # Use PersistentDataset cache
    )

    print(f"Dataset size: {len(train_ds)}")

    sampler_train = data.DistributedSampler(
        dataset=train_ds,
        shuffle=True,
        num_replicas=num_tasks,
        rank=global_rank,
    )

    train_loader = data.ThreadDataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler_train,
        collate_fn=custom_collate_fn,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
    )
    
    # ========================================================================
    # Create Val Dataset with PersistentDataset
    # ========================================================================
    print("Creating validation dataset...")
    val_ds = FinetuneDataset(
        config=config, 
        files=val_files, 
        attrs_dict=val_attrs_dict,
        label_dict=val_label_dict,
        text_dict=val_text_dict,
        text_dim=text_dim,  # Pass text dimension
        data_augmentation=imvals, 
        cache_dir=val_cache_dir,  # Use PersistentDataset cache
    )
    sampler_val = data.DistributedSampler(
        dataset=val_ds,
        shuffle=False,
        num_replicas=num_tasks,
        rank=global_rank,
    )
    val_loader = data.ThreadDataLoader(
        dataset=val_ds,
        batch_size=batch_size,
        sampler=sampler_val,
        collate_fn=custom_collate_fn,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=True,
    )
    
    # ========================================================================
    # Create Test Dataset with PersistentDataset
    # ========================================================================
    print("Creating test dataset...")
    test_ds = FinetuneDataset(
        config=config, 
        files=test_files, 
        attrs_dict=test_attrs_dict,
        label_dict=test_label_dict,
        text_dict=test_text_dict,
        text_dim=text_dim,  # Pass text dimension
        data_augmentation=imtests, 
        cache_dir=test_cache_dir,  # Use PersistentDataset cache
    )
    sampler_test = data.DistributedSampler(
        dataset=test_ds,
        shuffle=False,
        num_replicas=num_tasks,
        rank=global_rank,
    )
    test_loader = data.ThreadDataLoader(
        dataset=test_ds,
        batch_size=batch_size,
        sampler=sampler_test,
        collate_fn=custom_collate_fn,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=False,  # Must be False to get predictions for all test patients
    )

    print(f"Dataloaders created successfully!")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader, class_weights


def extract_tabpfn_features(df_train, df_val, df_test, combined_cols, label_col):
    """Extract TabPFN embeddings from tabular data."""
    print("Extracting TabPFN features...")
    from tabpfn_extensions import TabPFNClassifier
    from tabpfn_extensions.embedding import TabPFNEmbedding
    
    X_train = df_train[combined_cols].values
    X_val = df_val[combined_cols].values
    X_test = df_test[combined_cols].values
    
    y_train = df_train[label_col].values
    y_val = df_val[label_col].values
    y_test = df_test[label_col].values
    
    clf = TabPFNClassifier(n_estimators=1, random_state=42)
    embedding_extractor = TabPFNEmbedding(tabpfn_clf=clf, n_fold=5)
    
    train_embeddings = embedding_extractor.get_embeddings(
        X_train, y_train, X_train, data_source="train",
    )
    val_embeddings = embedding_extractor.get_embeddings(
        X_train, y_train, X_val, data_source="test",
    )
    test_embeddings = embedding_extractor.get_embeddings(
        X_train, y_train, X_test, data_source="test",
    )
    
    del clf
    del embedding_extractor
    
    return train_embeddings[0], val_embeddings[0], test_embeddings[0]


def read_pkl(file_path):
    """Load pickle file."""
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
        data = {k: v for k, v in data.items() if k != 'embedding'}
    return data