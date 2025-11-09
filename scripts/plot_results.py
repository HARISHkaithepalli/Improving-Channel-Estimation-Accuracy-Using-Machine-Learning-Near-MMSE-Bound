"""
plot_results.py - Visualize training results and model performance
Usage: python scripts/plot_results.py --log-dir results/training_logs/ --output-dir results/figures/
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import json
from pathlib import Path
from typing import Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11


def load_training_log(log_file: str) -> Dict:
    """
    Load training log from JSON file
    
    Args:
        log_file: Path to log file
        
    Returns:
        Dictionary with training metrics
    """
    with open(log_file, 'r') as f:
        log_data = json.load(f)
    return log_data


def plot_training_curves(log_data: Dict, output_dir: str) -> None:
    """
    Plot training loss and validation loss curves
    
    Args:
        log_data: Training log data
        output_dir: Output directory for saving plots
    """
    logger.info("Plotting training curves...")
    
    epochs = log_data.get('epochs', [])
    train_loss = log_data.get('train_loss', [])
    val_loss = log_data.get('val_loss', [])
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(epochs, train_loss, marker='o', label='Training Loss', linewidth=2)
    ax.plot(epochs, val_loss, marker='s', label='Validation Loss', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.set_title('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    output_file = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_file}")
    plt.close()


def plot_nmse_vs_snr(nmse_data: Dict, output_dir: str) -> None:
    """
    Plot NMSE (Normalized Mean Square Error) vs SNR
    
    Args:
        nmse_data: NMSE results at different SNR levels
        output_dir: Output directory
    """
    logger.info("Plotting NMSE vs SNR...")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for method, snr_values in nmse_data.items():
        snrs = list(snr_values.keys())
        nmses = list(snr_values.values())
        
        ax.plot(snrs, nmses, marker='o', label=method, linewidth=2, markersize=8)
    
    ax.set_xlabel('SNR (dB)', fontsize=12)
    ax.set_ylabel('NMSE (dB)', fontsize=12)
    ax.set_title('NMSE vs SNR Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    output_file = os.path.join(output_dir, 'nmse_vs_snr.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_file}")
    plt.close()


def plot_ber_vs_snr(ber_data: Dict, output_dir: str) -> None:
    """
    Plot BER (Bit Error Rate) vs SNR
    
    Args:
        ber_data: BER results at different SNR levels
        output_dir: Output directory
    """
    logger.info("Plotting BER vs SNR...")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for method, snr_values in ber_data.items():
        snrs = list(snr_values.keys())
        bers = list(snr_values.values())
        
        ax.semilogy(snrs, bers, marker='o', label=method, linewidth=2, markersize=8)
    
    ax.set_xlabel('SNR (dB)', fontsize=12)
    ax.set_ylabel('BER', fontsize=12)
    ax.set_title('BER vs SNR Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')
    
    output_file = os.path.join(output_dir, 'ber_vs_snr.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_file}")
    plt.close()


def plot_metric_comparison(metrics_data: Dict, output_dir: str) -> None:
    """
    Plot comparison of multiple metrics across methods
    
    Args:
        metrics_data: Dictionary of metrics for different methods
        output_dir: Output directory
    """
    logger.info("Plotting metric comparison...")
    
    methods = list(metrics_data.keys())
    metric_names = list(metrics_data[methods[0]].keys()) if methods else []
    
    fig, axes = plt.subplots(1, len(metric_names), figsize=(15, 5))
    
    if len(metric_names) == 1:
        axes = [axes]
    
    for idx, metric in enumerate(metric_names):
        values = [metrics_data[method][metric] for method in methods]
        
        axes[idx].bar(methods, values, color=sns.color_palette("husl", len(methods)))
        axes[idx].set_ylabel(metric, fontsize=11)
        axes[idx].set_title(metric, fontsize=12, fontweight='bold')
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'metric_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_file}")
    plt.close()


def plot_estimation_error_distribution(predictions: np.ndarray, 
                                       ground_truth: np.ndarray,
                                       output_dir: str) -> None:
    """
    Plot histogram of estimation errors
    
    Args:
        predictions: Predicted channel estimates
        ground_truth: Ground truth channel
        output_dir: Output directory
    """
    logger.info("Plotting estimation error distribution...")
    
    errors = np.abs(predictions - ground_truth)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Error histogram
    axes[0].hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_xlabel('Absolute Error', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title('Error Distribution', fontsize=12, fontweight='bold')
    axes[0].axvline(np.mean(errors), color='red', linestyle='--', 
                    label=f'Mean: {np.mean(errors):.4f}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Cumulative distribution
    sorted_errors = np.sort(errors)
    cdf = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
    axes[1].plot(sorted_errors, cdf, linewidth=2, color='steelblue')
    axes[1].set_xlabel('Absolute Error', fontsize=11)
    axes[1].set_ylabel('CDF', fontsize=11)
    axes[1].set_title('Cumulative Distribution of Errors', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'error_distribution.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_file}")
    plt.close()


def plot_channel_estimation_samples(true_channels: np.ndarray,
                                    estimated_channels: np.ndarray,
                                    num_samples: int = 5,
                                    output_dir: str = None) -> None:
    """
    Plot sample channel estimations vs ground truth
    
    Args:
        true_channels: Ground truth channels
        estimated_channels: Estimated channels
        num_samples: Number of samples to plot
        output_dir: Output directory
    """
    logger.info(f"Plotting {num_samples} channel estimation samples...")
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(14, 4*num_samples))
    
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        # True channel
        axes[i][0].plot(np.abs(true_channels[i]), marker='o', linewidth=2)
        axes[i][0].set_ylabel('Magnitude', fontsize=10)
        axes[i][0].set_title(f'Ground Truth Channel {i+1}', fontsize=11, fontweight='bold')
        axes[i][0].grid(True, alpha=0.3)
        
        # Estimated channel
        axes[i][1].plot(np.abs(estimated_channels[i]), marker='s', linewidth=2, color='orange')
        axes[i][1].set_ylabel('Magnitude', fontsize=10)
        axes[i][1].set_title(f'Estimated Channel {i+1}', fontsize=11, fontweight='bold')
        axes[i][1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'channel_estimation_samples.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_file}")
    plt.close()


def generate_sample_plots(output_dir: str) -> None:
    """
    Generate sample plots for demonstration
    
    Args:
        output_dir: Output directory
    """
    logger.info("Generating sample plots for demonstration...")
    
    # Sample training data
    epochs = np.arange(1, 101)
    train_loss = 0.5 * np.exp(-0.03 * epochs) + 0.01 * np.random.randn(100)
    val_loss = 0.48 * np.exp(-0.025 * epochs) + 0.015 * np.random.randn(100)
    
    log_data = {
        'epochs': epochs.tolist(),
        'train_loss': train_loss.tolist(),
        'val_loss': val_loss.tolist(),
    }
    
    plot_training_curves(log_data, output_dir)
    
    # Sample NMSE data
    snr_range = np.arange(-5, 25, 5)
    nmse_data = {
        'LS Estimator': {str(snr): -5 + 0.5*snr for snr in snr_range},
        'LMMSE Estimator': {str(snr): -7 + 0.3*snr for snr in snr_range},
        'DNN Model': {str(snr): -8 + 0.25*snr for snr in snr_range},
        'Proposed ML Model': {str(snr): -9 + 0.2*snr for snr in snr_range},
    }
    
    plot_nmse_vs_snr(nmse_data, output_dir)
    
    # Sample error distribution
    predictions = np.random.randn(1000) * 0.5 + 0.1
    ground_truth = np.random.randn(1000) * 0.5
    
    plot_estimation_error_distribution(predictions, ground_truth, output_dir)
    
    logger.info("Sample plots generated successfully!")


def main():
    """Main plotting function"""
    parser = argparse.ArgumentParser(description='Plot training results')
    parser.add_argument('--log-dir', type=str, default='results/training_logs/',
                       help='Training log directory')
    parser.add_argument('--output-dir', type=str, default='results/figures/',
                       help='Output directory for plots')
    parser.add_argument('--demo', action='store_true',
                       help='Generate demo plots')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("="*60)
    logger.info("Plotting Results")
    logger.info("="*60)
    
    if args.demo:
        generate_sample_plots(args.output_dir)
    else:
        logger.info(f"Log directory: {args.log_dir}")
        logger.info(f"Output directory: {args.output_dir}")
        
        # Look for log files
        if os.path.exists(args.log_dir):
            log_files = list(Path(args.log_dir).glob('*.json'))
            if log_files:
                for log_file in log_files:
                    logger.info(f"Processing: {log_file}")
                    log_data = load_training_log(str(log_file))
                    plot_training_curves(log_data, args.output_dir)
            else:
                logger.warning("No log files found. Use --demo to generate sample plots.")
        else:
            logger.warning(f"Log directory not found: {args.log_dir}")
            logger.info("Use --demo flag to generate demonstration plots.")
            generate_sample_plots(args.output_dir)
    
    logger.info("Plotting completed!")


if __name__ == '__main__':
    main()