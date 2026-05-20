"""
Pre-compute text embeddings for all H&P notes WITH hierarchical chunking.
Run this ONCE before training on a single GPU.
"""
import os
import sys
import time
import pandas as pd
import torch
import pickle
import wandb
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.text_encoder import ClinicalTextEncoder

def main():
    # Configuration
    csv_path = '/path/to/dataset.csv'  # Path to dataset CSV file
    text_col = 'h&p'
    output_path = './data/DC_text_embeddings_medgemma-1.5-4b-new-mean.pkl'
    
    model_name = 'google/medgemma-1.5-4b-it'
    use_quantization = True
    batch_size = 1  # Process one at a time due to chunking
    max_length = 8192  # Increased from 4096
    chunk_overlap = 512

    # Initialize W&B
    run = wandb.init(
        project='headct_ft',
        name=f'precompute_text_embeddings_{model_name.split("/")[-1]}',
        config={
            'model_name':      model_name,
            'use_quantization': use_quantization,
            'max_length':       max_length,
            'chunk_overlap':    chunk_overlap,
            'pooling_strategy': 'mean',
            'csv_path':         csv_path,
            'output_path':      output_path,
        },
    )

    # Load CSV
    print(f"Loading CSV from {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Total rows: {len(df)}")
    
    # Create text dictionary
    text_dict = {}
    missing_count = 0
    
    for idx, row in df.iterrows():
        fname = row['img_path']
        text = row[text_col]
        
        if pd.notna(text) and len(str(text).strip()) > 0:
            text_dict[fname] = str(text)
        else:
            text_dict[fname] = ""  # Empty string for missing
            missing_count += 1
    
    print(f"\nLoaded {len(text_dict)} records:")
    print(f"  - {len(text_dict) - missing_count} with H&P notes")
    print(f"  - {missing_count} missing (will use empty embeddings)")
    
    # Initialize encoder with chunking support
    print(f"\nInitializing {model_name} with hierarchical chunking...")
    encoder = ClinicalTextEncoder(
        model_name=model_name,
        use_quantization=use_quantization,
        freeze_encoder=True,
        pooling_strategy="mean",
        max_length=max_length,
        chunk_overlap=chunk_overlap,
        device="cuda",
    )
    
    # Pre-compute embeddings
    print(f"\nPre-computing embeddings with chunking for long texts...")
    print(f"  Max length per chunk: {max_length} tokens")
    print(f"  Chunk overlap: {chunk_overlap} tokens")
    print(f"  Processing one text at a time (chunking is sequential)")
    
    encoder.eval()
    
    fnames = list(text_dict.keys())
    texts = [text_dict[fname] for fname in fnames]
    
    embedding_dict = {}
    long_text_count = 0
    error_count = 0
    total_start = time.time()

    with torch.no_grad():
        for i, (fname, text) in enumerate(tqdm(zip(fnames, texts), total=len(fnames), desc="Processing notes")):
            try:
                # Check if text will be chunked
                tokens = encoder.tokenizer(text, truncation=False)
                num_tokens = len(tokens['input_ids'])

                if num_tokens > max_length:
                    long_text_count += 1
                    if long_text_count <= 5:  # Show first 5
                        print(f"\n  Long text detected: {num_tokens} tokens (will use {(num_tokens // (max_length - chunk_overlap)) + 1} chunks)")

                # Encode (with automatic chunking if needed)
                embedding = encoder([text])  # [1, hidden_dim]

                # Store as CPU tensor
                embedding_dict[fname] = embedding[0].cpu()

            except Exception as e:
                print(f"\nError processing {fname}: {e}")
                print(f"Text length: {len(text)} chars, {num_tokens} tokens")
                embedding_dict[fname] = torch.zeros(encoder.hidden_size)
                error_count += 1

            # Log every 50 samples
            if (i + 1) % 50 == 0:
                elapsed = time.time() - total_start
                gpu_mem_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
                wandb.log({
                    'samples_processed': i + 1,
                    'elapsed_minutes':   elapsed / 60,
                    'samples_per_sec':   (i + 1) / elapsed,
                    'gpu_peak_mem_gb':   gpu_mem_gb,
                    'long_text_count':   long_text_count,
                })

    total_elapsed = time.time() - total_start
    print(f"\n✓ Processed {len(embedding_dict)} embeddings")
    print(f"  - {long_text_count} texts required chunking (>{max_length} tokens)")
    print(f"  - {len(embedding_dict) - long_text_count} texts fit in single chunk")
    print(f"  - {error_count} errors (zero embeddings used as fallback)")
    print(f"  - Total time: {total_elapsed / 60:.1f} min")
    
    # Save embeddings
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"\nSaving {len(embedding_dict)} embeddings to {output_path}...")
    with open(output_path, 'wb') as f:
        pickle.dump(embedding_dict, f)
    
    # Verify
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"✓ Saved successfully ({file_size_mb:.1f} MB)")
    
    # Test loading
    print("\nVerifying saved embeddings...")
    with open(output_path, 'rb') as f:
        loaded = pickle.load(f)
    
    sample_fname = list(loaded.keys())[0]
    sample_emb = loaded[sample_fname]
    print(f"  Sample embedding shape: {sample_emb.shape}")
    print(f"  Sample embedding dtype: {sample_emb.dtype}")
    print(f"  Total embeddings: {len(loaded)}")
    print("\n✓ Pre-computation complete!")
    print(f"\nNOTE: Update datasets.py to use: {output_path}")

    # Final W&B summary
    gpu_mem_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    wandb.summary.update({
        'total_embeddings':    len(embedding_dict),
        'long_texts_chunked':  long_text_count,
        'errors':              error_count,
        'embedding_dim':       list(embedding_dict.values())[0].shape[0],
        'total_minutes':       total_elapsed / 60,
        'gpu_peak_mem_gb':     gpu_mem_gb,
        'output_path':         output_path,
        'output_size_mb':      os.path.getsize(output_path) / (1024 * 1024),
    })
    run.finish()

if __name__ == "__main__":
    main()
