"""
preprocess_data.py - Preprocess and normalize channel estimation data
Usage: python scripts/preprocess_data.py --input data/raw/channel_data.npz --output data/processed/
"""

import os
import sys
import argparse
import numpy as np
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def normalize_data(X: np.ndarray, Y: np.ndarray, 
                   fit_scaler: bool = True,
                   scaler_X: StandardScaler = None,
                   scaler_Y: StandardScaler = None) -> tuple:
    """
    Normalize input and output data using StandardScaler
    
    Args:
        X: Input data (pilots)
        Y: Output data (channel)
        fit_scaler: Whether to fit new scalers
        scaler_X: Pre-fitted scaler for X
        scaler_Y: Pre-fitted scaler for Y
        
    Returns:
        Tuple of (X_normalized, Y_normalized, scaler_X, scaler_Y)
    """
    logger.info("Normalizing data...")
    
    if fit_scaler:
        scaler_X = StandardScaler()
        scaler_Y = StandardScaler()
        
        X_norm = scaler_X.fit_transform(X)
        Y_norm = scaler_Y.fit_transform(Y)
        
        logger.info(f"X - Mean: {scaler_X.mean_}, Std: {scaler_X.scale_}")
        logger.info(f"Y - Mean: {scaler_Y.mean_}, Std: {scaler_Y.scale_}")
    else:
        X_norm = scaler_X.transform(X)
        Y_norm = scaler_Y.transform(Y)
    
    return X_norm, Y_norm, scaler_X, scaler_Y


def split_train_val_test(X: np.ndarray, Y: np.ndarray,
                         train_ratio: float = 0.8,
                         val_ratio: float = 0.1,
                         test_ratio: float = 0.1,
                         seed: int = None) -> dict:
    """
    Split data into train, validation, and test sets
    
    Args:
        X: Input data
        Y: Output data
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
    indices = np.random.permutation(total_samples)
    
    train_size = int(total_samples * train_ratio)
    val_size = int(total_samples * val_ratio)
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]
    
    split_data = {
        'X_train': X[train_idx],
        'Y_train': Y[train_idx],
        'X_val': X[val_idx],
        'Y_val': Y[val_idx],
        'X_test': X[test_idx],
        'Y_test': Y[test_idx],
    }
    
    logger.info(f"Train set: {len(train_idx)} samples ({train_ratio*100:.1f}%)")
    logger.info(f"Val set: {len(val_idx)} samples ({val_ratio*100:.1f}%)")
    logger.info(f"Test set: {len(test_idx)} samples ({test_ratio*100:.1f}%)")
    
    return split_data


def handle_complex_features(X: np.ndarray, Y: np.ndarray) -> tuple:
    """
    Handle complex-valued features for neural networks
    
    Args:
        X: Input features
        Y: Output features
        
    Returns:
        Tuple of (X_processed, Y_processed)
    """
    logger.info("Processing complex-valued features...")
    
    # Check if data is already real (concatenated complex)
    if np.iscomplexobj(X):
        logger.info("Converting complex input to real (real/imag separation)")
        X_real = np.real(X).astype(np.float32)
        X_imag = np.imag(X).astype(np.float32)
        X = np.concatenate([X_real, X_imag], axis=1)
    
    if np.iscomplexobj(Y):
        logger.info("Converting complex output to real (real/imag separation)")
        Y_real = np.real(Y).astype(np.float32)
        Y_imag = np.imag(Y).astype(np.float32)
        Y = np.concatenate([Y_real, Y_imag], axis=1)
    
    return X.astype(np.float32), Y.astype(np.float32)


def compute_statistics(X: np.ndarray, Y: np.ndarray) -> dict:
    """
    Compute data statistics for reporting
    
    Args:
        X: Input data
        Y: Output data
        
    Returns:
        Dictionary of statistics
    """
    stats = {
        'X_shape': X.shape,
        'Y_shape': Y.shape,
        'X_mean': np.mean(X),
        'X_std': np.std(X),
        'X_min': np.min(X),
        'X_max': np.max(X),
        'Y_mean': np.mean(Y),
        'Y_std': np.std(Y),
        'Y_min': np.min(Y),
        'Y_max': np.max(Y),
    }
    
    logger.info("\n" + "="*60)
    logger.info("DATA STATISTICS")
    logger.info("="*60)
    logger.info(f"Input (X) Shape: {stats['X_shape']}")
    logger.info(f"Output (Y) Shape: {stats['Y_shape']}")
    logger.info(f"\nInput (X):")
    logger.info(f"  Mean: {stats['X_mean']:.6f}")
    logger.info(f"  Std: {stats['X_std']:.6f}")
    logger.info(f"  Min: {stats['X_min']:.6f}")
    logger.info(f"  Max: {stats['X_max']:.6f}")
    logger.info(f"\nOutput (Y):")
    logger.info(f"  Mean: {stats['Y_mean']:.6f}")
    logger.info(f"  Std: {stats['Y_std']:.6f}")
    logger.info(f"  Min: {stats['Y_min']:.6f}")
    logger.info(f"  Max: {stats['Y_max']:.6f}")
    logger.info("="*60 + "\n")
    
    return stats


def main():
    """Main preprocessing function"""
    parser = argparse.ArgumentParser(description='Preprocess channel data')
    parser.add_argument('--input', type=str, default='data/raw/channel_data.npz',
                       help='Input data file')
    parser.add_argument('--output', type=str, default='data/processed/',
                       help='Output directory')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                       help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.1,
                       help='Validation set ratio')
    parser.add_argument('--test-ratio', type=float, default=0.1,
                       help='Test set ratio')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--normalize', action='store_true',
                       help='Normalize data')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    logger.info("="*60)
    logger.info("Data Preprocessing")
    logger.info("="*60)
    
    # Load data
    logger.info(f"Loading data from: {args.input}")
    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        logger.info("Please ensure the file exists or generate it using:")
        logger.info("  python scripts/generate-data.py --num-samples 10000 --snr-min -5 --snr-max 20")
        return
    
    if args.input.endswith('.npz'):
        data = np.load(args.input)
        X = data['X']
        Y = data['Y']
    else:
        logger.error("Unsupported file format. Use .npz files.")
        return
    
    logger.info(f"Loaded data shapes: X={X.shape}, Y={Y.shape}")
    
    # Handle complex features
    X, Y = handle_complex_features(X, Y)
    
    # Compute statistics before preprocessing
    stats_before = compute_statistics(X, Y)
    
    # Normalize data
    scaler_X = None
    scaler_Y = None
    if args.normalize:
        X, Y, scaler_X, scaler_Y = normalize_data(X, Y, fit_scaler=True)
        stats_after = compute_statistics(X, Y)
    
    # Split data
    split_data = split_train_val_test(
        X, Y,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )
    
    # Save processed data
    logger.info(f"\nSaving processed data to: {args.output}")
    
    # Save each split
    for key, value in split_data.items():
        filename = os.path.join(args.output, f"{key}.npy")
        np.save(filename, value)
        logger.info(f"  Saved: {filename}")
    
    # Save scalers if normalization was applied
    if args.normalize:
        scaler_file = os.path.join(args.output, 'scalers.pkl')
        with open(scaler_file, 'wb') as f:
            pickle.dump({'scaler_X': scaler_X, 'scaler_Y': scaler_Y}, f)
        logger.info(f"  Saved: {scaler_file}")
    
    # Save metadata
    metadata = {
        'train_ratio': args.train_ratio,
        'val_ratio': args.val_ratio,
        'test_ratio': args.test_ratio,
        'normalized': args.normalize,
        'seed': args.seed,
        'statistics': stats_before,
    }
    
    import json
    metadata_file = os.path.join(args.output, 'metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info(f"  Saved: {metadata_file}")
    
    logger.info("\nPreprocessing completed!")


if __name__ == '__main__':
    main()