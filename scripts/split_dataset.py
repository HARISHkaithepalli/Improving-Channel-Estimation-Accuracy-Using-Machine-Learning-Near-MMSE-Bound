"""
split_dataset.py - Split preprocessed data into train/validation/test sets
Usage: python scripts/split_dataset.py --input data/processed/ --output data/splits/
"""

import os
import sys
import argparse
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_preprocessed_data(input_dir: str) -> Dict[str, np.ndarray]:
    """
    Load preprocessed data from directory
    
    Args:
        input_dir: Directory containing preprocessed data files
        
    Returns:
        Dictionary with train/val/test data
    """
    logger.info(f"Loading preprocessed data from: {input_dir}")
    
    data = {}
    
    # Try to load individual split files first
    split_files = {
        'X_train': 'X_train.npy',
        'Y_train': 'Y_train.npy',
        'X_val': 'X_val.npy',
        'Y_val': 'Y_val.npy',
        'X_test': 'X_test.npy',
        'Y_test': 'Y_test.npy',
    }
    
    all_exist = True
    for key, filename in split_files.items():
        filepath = os.path.join(input_dir, filename)
        if os.path.exists(filepath):
            data[key] = np.load(filepath)
            logger.info(f"Loaded {key}: {data[key].shape}")
        else:
            all_exist = False
    
    if all_exist:
        logger.info("All split files found. Using existing splits.")
        return data
    
    # If individual files don't exist, try to load combined file
    combined_file = os.path.join(input_dir, 'channel_data.npz')
    if os.path.exists(combined_file):
        logger.info(f"Loading combined data from: {combined_file}")
        loaded_data = np.load(combined_file)
        X = loaded_data['X']
        Y = loaded_data['Y']
        logger.info(f"Loaded combined data: X={X.shape}, Y={Y.shape}")
        return {'X': X, 'Y': Y}
    
    raise FileNotFoundError(f"No data files found in {input_dir}")


def split_data_stratified(X: np.ndarray, Y: np.ndarray,
                         train_ratio: float = 0.8,
                         val_ratio: float = 0.1,
                         test_ratio: float = 0.1,
                         seed: int = None) -> Dict[str, np.ndarray]:
    """
    Split data into train/validation/test sets
    
    Args:
        X: Input data
        Y: Output (ground truth) data
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed
        
    Returns:
        Dictionary with split data
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_samples = len(X)
    
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if not (0.99 < total_ratio < 1.01):  # Allow small floating point error
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Create shuffled indices
    indices = np.random.permutation(total_samples)
    
    # Calculate split points
    train_size = int(total_samples * train_ratio)
    val_size = int(total_samples * val_ratio)
    
    # Split indices
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]
    
    # Create splits
    split_data = {
        'X_train': X[train_idx].astype(np.float32),
        'Y_train': Y[train_idx].astype(np.float32),
        'X_val': X[val_idx].astype(np.float32),
        'Y_val': Y[val_idx].astype(np.float32),
        'X_test': X[test_idx].astype(np.float32),
        'Y_test': Y[test_idx].astype(np.float32),
    }
    
    logger.info(f"\nData Split Summary:")
    logger.info(f"  Train: {len(train_idx)} samples ({train_ratio*100:.1f}%)")
    logger.info(f"  Val:   {len(val_idx)} samples ({val_ratio*100:.1f}%)")
    logger.info(f"  Test:  {len(test_idx)} samples ({test_ratio*100:.1f}%)")
    logger.info(f"  Total: {total_samples} samples")
    
    return split_data


def save_splits(split_data: Dict[str, np.ndarray], output_dir: str) -> None:
    """
    Save split data to files
    
    Args:
        split_data: Dictionary with split data
        output_dir: Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"\nSaving splits to: {output_dir}")
    
    for name, data in split_data.items():
        filepath = os.path.join(output_dir, f"{name}.npy")
        np.save(filepath, data)
        logger.info(f"  Saved: {name} -> {filepath} ({data.shape})")
    
    # Save metadata
    metadata = {
        'X_train_shape': split_data['X_train'].shape,
        'Y_train_shape': split_data['Y_train'].shape,
        'X_val_shape': split_data['X_val'].shape,
        'Y_val_shape': split_data['Y_val'].shape,
        'X_test_shape': split_data['X_test'].shape,
        'Y_test_shape': split_data['Y_test'].shape,
        'train_samples': len(split_data['X_train']),
        'val_samples': len(split_data['X_val']),
        'test_samples': len(split_data['X_test']),
    }
    
    metadata_file = os.path.join(output_dir, 'split_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"  Saved metadata: {metadata_file}")


def create_sample_data_if_needed(output_dir: str) -> Dict[str, np.ndarray]:
    """
    Create sample data if no data exists
    
    Args:
        output_dir: Output directory
        
    Returns:
        Dictionary with sample split data
    """
    logger.warning("No data found. Creating sample synthetic data for demonstration...")
    
    # Generate sample data
    num_samples_total = 1000
    input_size = 128
    output_size = 512
    
    X = np.random.randn(num_samples_total, input_size).astype(np.float32)
    Y = np.random.randn(num_samples_total, output_size).astype(np.float32)
    
    # Split data
    train_size = int(num_samples_total * 0.8)
    val_size = int(num_samples_total * 0.1)
    
    split_data = {
        'X_train': X[:train_size],
        'Y_train': Y[:train_size],
        'X_val': X[train_size:train_size + val_size],
        'Y_val': Y[train_size:train_size + val_size],
        'X_test': X[train_size + val_size:],
        'Y_test': Y[train_size + val_size:],
    }
    
    return split_data


def verify_splits(split_data: Dict[str, np.ndarray]) -> bool:
    """
    Verify data splits are valid
    
    Args:
        split_data: Split data dictionary
        
    Returns:
        True if valid, False otherwise
    """
    logger.info("\nVerifying data splits...")
    
    required_keys = ['X_train', 'Y_train', 'X_val', 'Y_val', 'X_test', 'Y_test']
    
    for key in required_keys:
        if key not in split_data:
            logger.error(f"Missing required split: {key}")
            return False
        
        data = split_data[key]
        if len(data) == 0:
            logger.error(f"Empty split: {key}")
            return False
        
        logger.info(f"  ✓ {key}: {data.shape}")
    
    # Verify X and Y shapes match
    if split_data['X_train'].shape[0] != split_data['Y_train'].shape[0]:
        logger.error("Train X and Y sample count mismatch")
        return False
    
    if split_data['X_val'].shape[0] != split_data['Y_val'].shape[0]:
        logger.error("Val X and Y sample count mismatch")
        return False
    
    if split_data['X_test'].shape[0] != split_data['Y_test'].shape[0]:
        logger.error("Test X and Y sample count mismatch")
        return False
    
    logger.info("✓ All splits verified successfully!")
    return True


def main():
    """Main splitting function"""
    parser = argparse.ArgumentParser(description='Split dataset into train/validation/test')
    parser.add_argument('--input', type=str, default='data/processed/',
                       help='Input data directory')
    parser.add_argument('--output', type=str, default='data/splits/',
                       help='Output directory for splits')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                       help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.1,
                       help='Validation set ratio')
    parser.add_argument('--test-ratio', type=float, default=0.1,
                       help='Test set ratio')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--demo', action='store_true',
                       help='Create demo data if none exists')
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("Dataset Splitting")
    logger.info("="*60)
    
    # Validate ratios
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if not (0.99 < total_ratio < 1.01):
        logger.error(f"Ratios must sum to 1.0, got {total_ratio}")
        return
    
    logger.info(f"Split ratios - Train: {args.train_ratio:.1%}, Val: {args.val_ratio:.1%}, Test: {args.test_ratio:.1%}")
    logger.info(f"Random seed: {args.seed}")
    
    # Load data
    try:
        data_dict = load_preprocessed_data(args.input)
        
        if 'X' in data_dict and 'Y' in data_dict:
            # Need to split combined data
            logger.info("Splitting combined data...")
            split_data = split_data_stratified(
                data_dict['X'],
                data_dict['Y'],
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                seed=args.seed
            )
        else:
            # Already split
            logger.info("Using existing splits...")
            split_data = data_dict
    
    except FileNotFoundError as e:
        if args.demo:
            logger.warning(str(e))
            # Create sample data if demo flag is set
            split_data = create_sample_data_if_needed(args.output)
            # Save the generated sample data
            save_splits(split_data, args.output)
        else:
            logger.error(f"Data not found: {e}")
            logger.info("Use --demo flag to create sample data")
            return
    
    # Verify splits
    if not verify_splits(split_data):
        logger.error("Split verification failed")
        return
    
    # Save splits
    save_splits(split_data, args.output)
    
    logger.info("\n" + "="*60)
    logger.info("Dataset splitting completed successfully!")
    logger.info("="*60)

if __name__ == '__main__':
    main()