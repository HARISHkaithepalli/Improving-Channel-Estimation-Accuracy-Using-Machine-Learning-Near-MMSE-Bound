"""
generate_data.py - Generate synthetic channel estimation datasets
Usage: python scripts/generate_data.py --num-samples 10000 --snr-min -5 --snr-max 20
"""

import os
import sys
import argparse
import numpy as np
import logging
from pathlib import Path
from typing import Tuple

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_rayleigh_channel(num_samples: int, input_size: int, 
                              output_size: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic Rayleigh fading channel data
    
    Args:
        num_samples: Number of samples to generate
        input_size: Size of input (pilot signals)
        output_size: Size of output (channel estimation)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (input_data, output_data)
    """
    if seed is not None:
        np.random.seed(seed)
    
    logger.info(f"Generating {num_samples} Rayleigh fading channel samples...")
    
    # Generate random complex channel coefficients
    real_part = np.random.randn(num_samples, output_size)
    imag_part = np.random.randn(num_samples, output_size)
    H = real_part + 1j * imag_part
    
    # Generate pilot signals (subset of channel)
    pilot_indices = np.linspace(0, output_size-1, input_size, dtype=int)
    Y_pilots = H[:, pilot_indices]
    
    # Add AWGN noise to pilots
    snr_linear = 10.0  # 10 dB SNR
    noise_power = 1.0 / snr_linear
    noise = np.sqrt(noise_power / 2) * (np.random.randn(*Y_pilots.shape) + 
                                         1j * np.random.randn(*Y_pilots.shape))
    Y_noisy = Y_pilots + noise
    
    # Convert complex to real (concatenate real and imaginary parts)
    X = np.concatenate([np.real(Y_noisy), np.imag(Y_noisy)], axis=1).astype(np.float32)
    Y = np.concatenate([np.real(H), np.imag(H)], axis=1).astype(np.float32)
    
    logger.info(f"Generated data shapes: X={X.shape}, Y={Y.shape}")
    
    return X, Y


def generate_cdl_like_channel(num_samples: int, input_size: int, 
                              output_size: int, num_paths: int = 25,
                              seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate CDL-like (Cluster Delay Line) channel data
    
    Args:
        num_samples: Number of samples
        input_size: Pilot signal size
        output_size: Channel output size
        num_paths: Number of propagation paths
        seed: Random seed
        
    Returns:
        Tuple of (input_data, output_data)
    """
    if seed is not None:
        np.random.seed(seed)
    
    logger.info(f"Generating {num_samples} CDL-like channel samples with {num_paths} paths...")
    
    # Generate path gains and delays
    path_gains = np.random.exponential(1.0, (num_samples, num_paths)) + 1j * np.random.exponential(1.0, (num_samples, num_paths))
    path_delays = np.random.uniform(0, 1e-6, (num_samples, num_paths))  # Time delays
    
    # Construct frequency response
    freq_range = np.fft.fftfreq(output_size, d=1/(output_size*1e6))
    H = np.zeros((num_samples, output_size), dtype=complex)
    
    for i in range(num_samples):
        h = np.zeros(output_size, dtype=complex)
        for p in range(num_paths):
            phase_shift = np.exp(-1j * 2 * np.pi * freq_range * path_delays[i, p])
            h += path_gains[i, p] * phase_shift
        H[i, :] = h / np.sqrt(num_paths)
    
    # Generate pilot observations
    pilot_indices = np.linspace(0, output_size-1, input_size, dtype=int)
    Y_pilots = H[:, pilot_indices]
    
    # Add noise
    snr_linear = 10.0
    noise_power = 1.0 / snr_linear
    noise = np.sqrt(noise_power / 2) * (np.random.randn(*Y_pilots.shape) + 
                                         1j * np.random.randn(*Y_pilots.shape))
    Y_noisy = Y_pilots + noise
    
    # Convert to real representation
    X = np.concatenate([np.real(Y_noisy), np.imag(Y_noisy)], axis=1).astype(np.float32)
    Y = np.concatenate([np.real(H), np.imag(H)], axis=1).astype(np.float32)
    
    logger.info(f"Generated CDL-like data shapes: X={X.shape}, Y={Y.shape}")
    
    return X, Y


def generate_snr_dataset(num_samples: int, input_size: int, output_size: int,
                         snr_min: float, snr_max: float, snr_step: float,
                         seed: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate dataset across multiple SNR levels
    
    Args:
        num_samples: Samples per SNR level
        input_size: Input size
        output_size: Output size
        snr_min: Minimum SNR in dB
        snr_max: Maximum SNR in dB
        snr_step: SNR step size
        seed: Random seed
        
    Returns:
        Tuple of (X_all, Y_all, SNR_levels)
    """
    if seed is not None:
        np.random.seed(seed)
    
    snr_levels = np.arange(snr_min, snr_max + snr_step, snr_step)
    logger.info(f"Generating dataset for SNR levels: {snr_levels} dB")
    
    X_all = []
    Y_all = []
    
    for snr_db in snr_levels:
        snr_linear = 10 ** (snr_db / 10)
        
        # Generate clean channel
        real_part = np.random.randn(num_samples, output_size)
        imag_part = np.random.randn(num_samples, output_size)
        H = real_part + 1j * imag_part
        
        # Get pilots
        pilot_indices = np.linspace(0, output_size-1, input_size, dtype=int)
        Y_pilots = H[:, pilot_indices]
        
        # Add AWGN at specified SNR
        noise_power = 1.0 / snr_linear
        noise = np.sqrt(noise_power / 2) * (np.random.randn(*Y_pilots.shape) + 
                                             1j * np.random.randn(*Y_pilots.shape))
        Y_noisy = Y_pilots + noise
        
        # Convert to real
        X = np.concatenate([np.real(Y_noisy), np.imag(Y_noisy)], axis=1).astype(np.float32)
        Y = np.concatenate([np.real(H), np.imag(H)], axis=1).astype(np.float32)
        
        X_all.append(X)
        Y_all.append(Y)
        
        logger.info(f"  Generated {num_samples} samples @ SNR={snr_db}dB")
    
    X_all = np.concatenate(X_all, axis=0)
    Y_all = np.concatenate(Y_all, axis=0)
    SNR_levels = snr_levels
    
    return X_all, Y_all, SNR_levels


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Generate channel estimation datasets')
    parser.add_argument('--num-samples', type=int, default=1000,
                       help='Number of samples per SNR level')
    parser.add_argument('--snr-min', type=float, default=-5,
                       help='Minimum SNR in dB')
    parser.add_argument('--snr-max', type=float, default=20,
                       help='Maximum SNR in dB')
    parser.add_argument('--snr-step', type=float, default=2.5,
                       help='SNR step size')
    parser.add_argument('--input-size', type=int, default=64,
                       help='Input (pilot) size')
    parser.add_argument('--output-size', type=int, default=256,
                       help='Output (channel) size')
    parser.add_argument('--model-type', type=str, default='rayleigh',
                       choices=['rayleigh', 'cdl'],
                       help='Channel model type')
    parser.add_argument('--output-dir', type=str, default='data/raw',
                       help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("="*60)
    logger.info("Channel Estimation Dataset Generation")
    logger.info("="*60)
    logger.info(f"Model Type: {args.model_type}")
    logger.info(f"Samples per SNR: {args.num_samples}")
    logger.info(f"SNR Range: {args.snr_min} to {args.snr_max} dB (step: {args.snr_step})")
    logger.info(f"Input Size: {args.input_size}")
    logger.info(f"Output Size: {args.output_size}")
    logger.info("="*60)
    
    # Generate dataset
    if args.model_type == 'rayleigh':
        X, Y = generate_rayleigh_channel(
            args.num_samples, args.input_size, args.output_size, args.seed
        )
    else:  # cdl
        X, Y = generate_cdl_like_channel(
            args.num_samples, args.input_size, args.output_size, seed=args.seed
        )
    
    # Save dataset
    output_file = os.path.join(args.output_dir, 
                               f'{args.model_type}_channel_data.npz')
    np.savez(output_file, X=X, Y=Y)
    logger.info(f"Dataset saved to: {output_file}")
    
    # Generate multi-SNR dataset
    X_snr, Y_snr, snr_levels = generate_snr_dataset(
        args.num_samples, args.input_size, args.output_size,
        args.snr_min, args.snr_max, args.snr_step, args.seed
    )
    
    output_snr_file = os.path.join(args.output_dir,
                                   f'{args.model_type}_channel_multisnr.npz')
    np.savez(output_snr_file, X=X_snr, Y=Y_snr, SNR_levels=snr_levels)
    logger.info(f"Multi-SNR dataset saved to: {output_snr_file}")
    logger.info("Data generation completed!")


if __name__ == '__main__':
    main()