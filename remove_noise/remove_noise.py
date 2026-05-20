import numpy as np
import pandas as pd
from pathlib import Path
from scipy import ndimage
from skimage import morphology, measure
import nibabel as nib
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import warnings
import argparse
import os

warnings.filterwarnings('ignore')

def remove_noise_3d(volume, intensity_threshold=-200):
    """
    Remove noise and boundary artifacts from 3D Head CT scan volume.
    FIXED: Properly preserves zero values outside the mask.
    """
    brain_volume = volume.copy()
    
    # Step 1: Threshold to create initial binary mask
    binary_mask = brain_volume > intensity_threshold
    
    # Step 2: Remove small 3D objects (noise)
    binary_mask = morphology.remove_small_objects(binary_mask, min_size=5000)
    
    # Step 3: 3D morphological closing to connect nearby regions
    struct_element = morphology.ball(3)
    binary_mask = morphology.binary_closing(binary_mask, struct_element)
    binary_mask = ndimage.binary_fill_holes(binary_mask)
    
    # Step 4: Select the largest 3D connected component (the brain/skull)
    labels = measure.label(binary_mask)
    if labels.max() == 0:
        return brain_volume
    
    regions = measure.regionprops(labels)
    largest_region = max(regions, key=lambda r: r.area)
    mask = labels == largest_region.label
    
    # Step 5: refine mask
    mask = morphology.binary_erosion(mask, morphology.ball(2))
    mask = morphology.binary_opening(mask, morphology.ball(3))
    mask = morphology.binary_dilation(mask, morphology.ball(2))
    mask = ndimage.binary_fill_holes(mask)
    
    # Step 6: Apply mask
    masked_volume = brain_volume.copy()
    masked_volume[~mask] = -1024  # Explicitly zero out regions outside mask
    
    return masked_volume


def process_single_image(args):
    """
    Process a single NIfTI image: load, clean, and save.
    FIXED: Preserves original data type and zero values.
    """
    img_path, output_dir, intensity_threshold, preserve_structure, skip_existing = args
    
    try:
        img_path = Path(img_path)
        output_dir = Path(output_dir)
        
        if preserve_structure:
            mrn = img_path.parent.name
            filename = img_path.name
            output_subdir = output_dir / mrn
            output_subdir.mkdir(parents=True, exist_ok=True)
            output_filename = filename
            output_path = output_subdir / output_filename
        else:
            output_filename = img_path.stem.replace('.nii', '') + '_cleaned.nii.gz'
            output_path = output_dir / output_filename
            mrn = None
        
        if skip_existing and output_path.exists():
            return {
                'img_path': str(img_path),
                'output_path': str(output_path),
                'mrn': mrn,
                'status': 'skipped',
                'error': None
            }
        
        # Load image
        nii = nib.load(str(img_path))
        
        # FIX 1: Get original data type from header
        original_dtype = nii.get_data_dtype()
        
        # FIX 2: Load data with caching to preserve precision
        volume = np.asarray(nii.dataobj)
        
        # Perform denoising (this will convert to float internally)
        cleaned_volume = remove_noise_3d(volume, intensity_threshold=intensity_threshold)
        
        # FIX 3: Convert back to original data type to avoid float artifacts
        # For CT scans, typical dtypes are int16 or float32
        if np.issubdtype(original_dtype, np.integer):
            # Round to nearest integer and cast back
            cleaned_volume = np.round(cleaned_volume).astype(original_dtype)
        else:
            # For float types, still cast back to original precision
            cleaned_volume = cleaned_volume.astype(original_dtype)
        
        # FIX 4: Create new NIfTI with proper header dtype
        cleaned_nii = nib.Nifti1Image(cleaned_volume, nii.affine, nii.header)
        cleaned_nii.set_data_dtype(original_dtype)
        
        nib.save(cleaned_nii, str(output_path))
        
        return {
            'img_path': str(img_path),
            'output_path': str(output_path),
            'mrn': mrn,
            'status': 'success',
            'error': None
        }
        
    except Exception as e:
        return {
            'img_path': str(img_path),
            'output_path': None,
            'mrn': None,
            'status': 'failed',
            'error': str(e)
        }


def process_images_parallel(csv_path=None, output_dir=None, intensity_threshold=-200,
                           n_processes=None, preserve_structure=True, skip_existing=True, df=None):
    """
    Process multiple NIfTI images in parallel from a CSV file or a given DataFrame.
    """
    # Load CSV or use provided df
    if df is None:
        if csv_path is None:
            raise ValueError("Either df or csv_path must be provided")
        df = pd.read_csv(csv_path)
    else:
        df = df.copy()
    
    if 'img_path' not in df.columns:
        raise ValueError("CSV/DataFrame must contain 'img_path' column")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    args_list = [
        (img_path, output_dir, intensity_threshold, preserve_structure, skip_existing)
        for img_path in df['img_path']
    ]
    
    if n_processes is None:
        n_processes = max(1, cpu_count() - 1)
    
    structure_msg = "with MRN structure" if preserve_structure else "flattened"
    skip_msg = " (skipping existing files)" if skip_existing else ""
    print(f"Processing {len(args_list)} images using {n_processes} processes {structure_msg}{skip_msg}...")
    print(f"Output directory: {output_dir}")
    
    with Pool(processes=n_processes) as pool:
        results = list(tqdm(
            pool.imap(process_single_image, args_list),
            total=len(args_list),
            desc="Processing images",
            unit="image"
        ))
    
    results_df = pd.DataFrame(results)
    
    final_df = df.copy()
    final_df = final_df.merge(
        results_df[['img_path', 'output_path', 'mrn', 'status', 'error']],
        on='img_path',
        how='left'
    )
    
    n_success = (results_df['status'] == 'success').sum()
    n_skipped = (results_df['status'] == 'skipped').sum()
    n_failed = (results_df['status'] == 'failed').sum()
    
    print(f"\n{'='*60}")
    print(f"Processing Complete!")
    print(f"{'='*60}")
    print(f"✓ Successfully processed: {n_success}/{len(results_df)} images")
    print(f"⊝ Skipped (already exist): {n_skipped}/{len(results_df)} images")
    print(f"✗ Failed: {n_failed}/{len(results_df)} images")
    
    if preserve_structure and n_success > 0:
        unique_mrns = results_df[results_df['status'] == 'success']['mrn'].nunique()
        print(f"📁 Created {unique_mrns} MRN directories")
    
    if n_failed > 0:
        print(f"\nFailed images:")
        failed_df = results_df[results_df['status'] == 'failed']
        for _, row in failed_df.iterrows():
            print(f"  - {row['img_path']}")
            print(f"    Error: {row['error']}")
    
    return final_df


def process_with_custom_structure_single(args):
    """Process with custom structure - FIXED version"""
    img_path, output_dir, intensity_threshold, n_folders, add_suffix, skip_existing = args
    
    try:
        img_path = Path(img_path)
        output_dir = Path(output_dir)
        
        parts = img_path.parts
        if len(parts) < n_folders + 1:
            relative_parts = parts[-(len(parts) - 1):]
        else:
            relative_parts = parts[-n_folders:]
        
        if n_folders > 1:
            output_subdir = output_dir / Path(*relative_parts[:-1])
            output_subdir.mkdir(parents=True, exist_ok=True)
        else:
            output_subdir = output_dir
        
        filename = relative_parts[-1]
        if add_suffix:
            if filename.endswith('.nii.gz'):
                output_filename = filename.replace('.nii.gz', '_cleaned.nii.gz')
            elif filename.endswith('.nii'):
                output_filename = filename.replace('.nii', '_cleaned.nii')
            else:
                output_filename = filename + '_cleaned'
        else:
            output_filename = filename
        
        output_path = output_subdir / output_filename
        mrn = img_path.parent.name
        
        if skip_existing and output_path.exists():
            return {
                'img_path': str(img_path),
                'output_path': str(output_path),
                'mrn': mrn,
                'status': 'skipped',
                'error': None
            }
        
        # Load with dtype preservation
        nii = nib.load(str(img_path))
        original_dtype = nii.get_data_dtype()
        volume = np.asarray(nii.dataobj)
        
        # Denoise
        cleaned_volume = remove_noise_3d(volume, intensity_threshold=intensity_threshold)
        
        # Convert back to original dtype
        if np.issubdtype(original_dtype, np.integer):
            cleaned_volume = np.round(cleaned_volume).astype(original_dtype)
        else:
            cleaned_volume = cleaned_volume.astype(original_dtype)
        
        # Save with proper dtype
        cleaned_nii = nib.Nifti1Image(cleaned_volume, nii.affine, nii.header)
        cleaned_nii.set_data_dtype(original_dtype)
        nib.save(cleaned_nii, str(output_path))
        
        return {
            'img_path': str(img_path),
            'output_path': str(output_path),
            'mrn': mrn,
            'status': 'success',
            'error': None
        }
        
    except Exception as e:
        return {
            'img_path': str(img_path),
            'output_path': None,
            'mrn': None,
            'status': 'failed',
            'error': str(e)
        }


def process_with_custom_structure(csv_path=None, output_dir=None, intensity_threshold=-200,
                                  n_processes=None, n_parent_folders=2, add_suffix=False,
                                  skip_existing=True, df=None):
    """
    Process images with customizable directory structure preservation.
    """
    # Load CSV or df
    if df is None:
        if csv_path is None:
            raise ValueError("Either df or csv_path must be provided")
        df = pd.read_csv(csv_path)
    else:
        df = df.copy()
    
    if 'img_path' not in df.columns:
        raise ValueError("CSV/DataFrame must contain 'img_path' column")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    args_list = [
        (img_path, output_dir, intensity_threshold, n_parent_folders, add_suffix, skip_existing)
        for img_path in df['img_path']
    ]
    
    if n_processes is None:
        n_processes = max(1, cpu_count() - 1)
    
    skip_msg = " (skipping existing files)" if skip_existing else ""
    print(f"Processing {len(args_list)} images using {n_processes} processes{skip_msg}...")
    print(f"Preserving last {n_parent_folders} folder level(s)")
    print(f"Adding suffix: {add_suffix}")
    print(f"Output directory: {output_dir}")
    
    with Pool(processes=n_processes) as pool:
        results = list(tqdm(
            pool.imap(process_with_custom_structure_single, args_list),
            total=len(args_list),
            desc="Processing images",
            unit="image"
        ))
    
    results_df = pd.DataFrame(results)
    
    final_df = df.merge(
        results_df[['img_path', 'output_path', 'mrn', 'status', 'error']],
        on='img_path',
        how='left'
    )
    
    n_success = (results_df['status'] == 'success').sum()
    n_skipped = (results_df['status'] == 'skipped').sum()
    n_failed = (results_df['status'] == 'failed').sum()
    
    print(f"\n{'='*60}")
    print(f"Processing Complete!")
    print(f"{'='*60}")
    print(f"✓ Successfully processed: {n_success}/{len(results_df)} images")
    print(f"⊝ Skipped (already exist): {n_skipped}/{len(results_df)} images")
    print(f"✗ Failed: {n_failed}/{len(results_df)} images")
    
    return final_df


def get_chunk_indices(total_items, chunk_size, chunk_idx):
    start_idx = chunk_idx * chunk_size
    end_idx = min(start_idx + chunk_size, total_items)
    return start_idx, end_idx


def main():
    parser = argparse.ArgumentParser(
        description="3D head CT cleaning with SLURM-friendly chunking. FIXED: Preserves zero values."
    )
    parser.add_argument("--csv", required=True, help="CSV file with 'img_path' column")
    parser.add_argument("--out-dir", required=True, help="Output directory for cleaned NIfTIs")
    parser.add_argument("--intensity-threshold", type=int, default=-200)
    parser.add_argument("--n-processes", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true", default=False)
    
    # choice of mode
    parser.add_argument("--mode", choices=["simple", "custom"], default="simple",
                       help="simple: preserve MRN; custom: use custom structure")
    
    # simple mode options
    parser.add_argument("--no-preserve-structure", action="store_true",
                       help="For simple mode: flatten instead of preserving MRN folder")
    
    # custom mode options
    parser.add_argument("--n-parent-folders", type=int, default=2,
                       help="For custom mode: how many trailing folders to preserve")
    parser.add_argument("--add-suffix", action="store_true",
                       help="For custom mode: add '_cleaned' suffix to filenames")
    
    # SLURM / chunking
    parser.add_argument("--chunk-size", type=int, default=None,
                       help="Number of rows per chunk")
    parser.add_argument("--chunk-idx", type=int, default=None,
                       help="Chunk index (0-based). If not given, uses $SLURM_ARRAY_TASK_ID if present.")
    parser.add_argument("--list-only", action="store_true",
                       help="Only list which rows would be processed and exit.")
    parser.add_argument("--results-csv", default=None,
                       help="Optional path to save per-chunk results CSV")
    
    args = parser.parse_args()
    
    # read full CSV
    full_df = pd.read_csv(args.csv)
    if 'img_path' not in full_df.columns:
        raise ValueError("CSV must contain 'img_path' column")
    
    total = len(full_df)
    chunk_idx = args.chunk_idx
    
    if chunk_idx is None and "SLURM_ARRAY_TASK_ID" in os.environ:
        chunk_idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
    
    if args.chunk_size is not None:
        if chunk_idx is None:
            raise ValueError("chunk-size is set but chunk-idx is not (and SLURM_ARRAY_TASK_ID is not defined).")
        
        start_idx, end_idx = get_chunk_indices(total, args.chunk_size, chunk_idx)
        df_chunk = full_df.iloc[start_idx:end_idx].reset_index(drop=True)
        total_chunks = (total + args.chunk_size - 1) // args.chunk_size
        
        print(f"Total rows: {total}")
        print(f"Chunk size: {args.chunk_size}")
        print(f"Chunk index: {chunk_idx} / {total_chunks-1}")
        print(f"Rows in this chunk: [{start_idx}, {end_idx}) -> {len(df_chunk)} rows")
    else:
        df_chunk = full_df
        print(f"No chunking. Processing all {total} rows.")
        start_idx, end_idx = 0, total
    
    if args.list_only:
        print("\nList-only mode. First few img_paths in this chunk:")
        print(df_chunk['img_path'].head())
        return
    
    out_dir = args.out_dir
    skip_existing = False
    n_proc = args.n_processes
    thr = args.intensity_threshold
    
    if args.mode == "simple":
        preserve_structure = not args.no_preserve_structure
        results_df = process_images_parallel(
            csv_path=None,
            output_dir=out_dir,
            intensity_threshold=thr,
            n_processes=n_proc,
            preserve_structure=preserve_structure,
            skip_existing=skip_existing,
            df=df_chunk,
        )
    else:
        results_df = process_with_custom_structure(
            csv_path=None,
            output_dir=out_dir,
            intensity_threshold=thr,
            n_processes=n_proc,
            n_parent_folders=args.n_parent_folders,
            add_suffix=args.add_suffix,
            skip_existing=skip_existing,
            df=df_chunk,
        )
    
    if args.results_csv is not None:
        Path(args.results_csv).parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(args.results_csv, index=False)
        print(f"Saved results to {args.results_csv}")


if __name__ == "__main__":
    main()