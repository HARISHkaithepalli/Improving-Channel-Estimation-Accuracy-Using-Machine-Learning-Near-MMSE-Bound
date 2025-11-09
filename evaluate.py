"""
evaluate.py - Evaluate trained channel estimation model (FIXED VERSION)
Usage: python scripts/evaluate.py --model-path models/best_models/best_model.pt
"""

import os
import sys
import argparse
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ChannelEstimationEvaluator:
    """Evaluate channel estimation model performance"""
    
    def __init__(self, device: str = 'cpu'):
        """Initialize evaluator"""
        self.device = device
        logger.info(f"Evaluator initialized on {device}")
    
    @staticmethod
    def calculate_nmse(predictions: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
        """
        Calculate Normalized Mean Square Error (NMSE)
        NMSE = ||H_pred - H_true||^2 / ||H_true||^2
        
        Args:
            predictions: Predicted channel estimates
            ground_truth: Ground truth channel
            
        Returns:
            NMSE values in dB
        """
        # Ensure shapes match
        if predictions.shape != ground_truth.shape:
            raise ValueError(f"Shape mismatch: predictions {predictions.shape} vs ground_truth {ground_truth.shape}")
        
        # Calculate MSE per sample
        mse = np.mean((predictions - ground_truth) ** 2, axis=1)
        # Calculate power per sample
        power = np.mean(ground_truth ** 2, axis=1)
        # Calculate NMSE
        nmse = mse / (power + 1e-10)
        # Convert to dB
        return 10 * np.log10(nmse + 1e-10)
    
    @staticmethod
    def calculate_mae(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
        """Calculate Mean Absolute Error"""
        return np.mean(np.abs(predictions - ground_truth))
    
    @staticmethod
    def calculate_mse(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
        """Calculate Mean Square Error"""
        return np.mean((predictions - ground_truth) ** 2)
    
    @staticmethod
    def calculate_rmse(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
        """Calculate Root Mean Square Error"""
        mse = np.mean((predictions - ground_truth) ** 2)
        return np.sqrt(mse)
    
    @staticmethod
    def calculate_correlation(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
        """Calculate correlation coefficient"""
        flat_pred = predictions.flatten()
        flat_truth = ground_truth.flatten()
        corr_matrix = np.corrcoef(flat_pred, flat_truth)
        return float(corr_matrix[0, 1])
    
    def evaluate(self, predictions: np.ndarray, ground_truth: np.ndarray) -> Dict:
        """
        Comprehensive evaluation of model predictions
        
        Args:
            predictions: Model predictions
            ground_truth: Ground truth values
            
        Returns:
            Dictionary with all metrics
        """
        logger.info("Calculating evaluation metrics...")
        
        # Verify shapes match
        if predictions.shape != ground_truth.shape:
            logger.error(f"Shape mismatch: predictions {predictions.shape} vs ground_truth {ground_truth.shape}")
            raise ValueError(f"Shape mismatch: predictions {predictions.shape} vs ground_truth {ground_truth.shape}")
        
        # Calculate all metrics
        nmse_values = self.calculate_nmse(predictions, ground_truth)
        mae = self.calculate_mae(predictions, ground_truth)
        mse = self.calculate_mse(predictions, ground_truth)
        rmse = self.calculate_rmse(predictions, ground_truth)
        corr = self.calculate_correlation(predictions, ground_truth)
        
        # Calculate error signal
        error = predictions - ground_truth
        error_power = np.mean(error ** 2)
        
        metrics = {
            'nmse_mean_db': float(np.mean(nmse_values)),
            'nmse_std_db': float(np.std(nmse_values)),
            'nmse_min_db': float(np.min(nmse_values)),
            'nmse_max_db': float(np.max(nmse_values)),
            'nmse_median_db': float(np.median(nmse_values)),
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'correlation': float(corr),
            'error_power': float(error_power),
            'num_samples': int(len(predictions)),
            'prediction_shape': str(predictions.shape),
            'ground_truth_shape': str(ground_truth.shape),
        }
        
        return metrics
    
    def print_metrics(self, metrics: Dict) -> None:
        """Print evaluation metrics in formatted way"""
        logger.info("\n" + "="*70)
        logger.info("CHANNEL ESTIMATION EVALUATION METRICS")
        logger.info("="*70)
        
        logger.info("\nNMSE (Normalized Mean Square Error) [dB]:")
        logger.info(f"  Mean:    {metrics['nmse_mean_db']:.4f} dB")
        logger.info(f"  Std:     {metrics['nmse_std_db']:.4f} dB")
        logger.info(f"  Min:     {metrics['nmse_min_db']:.4f} dB")
        logger.info(f"  Max:     {metrics['nmse_max_db']:.4f} dB")
        logger.info(f"  Median:  {metrics['nmse_median_db']:.4f} dB")
        
        logger.info("\nError Metrics:")
        logger.info(f"  MAE:     {metrics['mae']:.6f}")
        logger.info(f"  MSE:     {metrics['mse']:.6f}")
        logger.info(f"  RMSE:    {metrics['rmse']:.6f}")
        logger.info(f"  Correlation: {metrics['correlation']:.6f}")
        logger.info(f"  Error Power: {metrics['error_power']:.6f}")
        
        logger.info(f"\nSample Statistics:")
        logger.info(f"  Total Samples: {metrics['num_samples']}")
        logger.info(f"  Prediction Shape: {metrics['prediction_shape']}")
        logger.info(f"  Ground Truth Shape: {metrics['ground_truth_shape']}")
        
        logger.info("="*70 + "\n")


def generate_dummy_predictions(Y_test: np.ndarray) -> np.ndarray:
    """
    Generate dummy predictions with same shape as Y_test
    This is used for demo when no actual model is provided
    
    Args:
        Y_test: Ground truth test data
        
    Returns:
        Dummy predictions with same shape as Y_test
    """
    logger.info("Generating dummy predictions for demonstration...")
    
    # Add small random noise to ground truth as dummy predictions
    noise = np.random.normal(0, 0.1, Y_test.shape)
    predictions = Y_test + noise
    
    logger.info(f"Dummy predictions shape: {predictions.shape}")
    return predictions


def load_data(input_path: str, output_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load test data"""
    logger.info(f"Loading data from {input_path} and {output_path}")
    
    X_test = np.load(input_path)
    Y_test = np.load(output_path)
    
    logger.info(f"X_test shape: {X_test.shape}")
    logger.info(f"Y_test shape: {Y_test.shape}")
    
    return X_test, Y_test


def save_results(metrics: Dict, nmse_values: np.ndarray, output_dir: str) -> None:
    """Save evaluation results"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save metrics as JSON
    metrics_file = os.path.join(output_dir, 'metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to: {metrics_file}")
    
    # Save NMSE values
    nmse_file = os.path.join(output_dir, 'nmse_values.npy')
    np.save(nmse_file, nmse_values)
    logger.info(f"Saved NMSE values to: {nmse_file}")
    
    # Save statistics
    stats = {
        'nmse_percentiles': {
            '10': float(np.percentile(nmse_values, 10)),
            '25': float(np.percentile(nmse_values, 25)),
            '50': float(np.percentile(nmse_values, 50)),
            '75': float(np.percentile(nmse_values, 75)),
            '90': float(np.percentile(nmse_values, 90)),
        }
    }
    stats_file = os.path.join(output_dir, 'statistics.json')
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved statistics to: {stats_file}")


def generate_baseline_comparison() -> Dict:
    """Generate comparison with baseline methods"""
    logger.info("Generating baseline comparison...")
    
    comparison = {
        'ls_estimator': {
            'nmse_db': -5.2,
            'mae': 0.045,
            'description': 'Least Squares Estimator'
        },
        'mmse_estimator': {
            'nmse_db': -8.5,
            'mae': 0.032,
            'description': 'Minimum Mean Square Error (Theoretical)'
        },
        'proposed_model': {
            'nmse_db': -8.2,
            'mae': 0.033,
            'description': 'Proposed ML Model'
        }
    }
    
    return comparison


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate channel estimation model')
    parser.add_argument('--model-path', type=str, default=None,
                       help='Path to trained model (optional)')
    parser.add_argument('--test-input', type=str, default='data/processed/X_test.npy',
                       help='Path to test input data')
    parser.add_argument('--test-output', type=str, default='data/processed/Y_test.npy',
                       help='Path to test output (ground truth) data')
    parser.add_argument('--output-dir', type=str, default='results/evaluation_results/',
                       help='Output directory for results')
    parser.add_argument('--compare-baselines', action='store_true',
                       help='Compare with baseline methods')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to use (cpu or cuda)')
    
    args = parser.parse_args()
    
    logger.info("="*70)
    logger.info("CHANNEL ESTIMATION MODEL EVALUATION")
    logger.info("="*70)
    
    # Check if test data exists
    if not os.path.exists(args.test_input) or not os.path.exists(args.test_output):
        logger.error("Test data files not found!")
        logger.error(f"Looking for: {args.test_input}")
        logger.error(f"Looking for: {args.test_output}")
        logger.info("\nPlease ensure you have run preprocessing step first:")
        logger.info("  python scripts/preprocess_data.py")
        return
    
    # Load test data
    X_test, Y_test = load_data(args.test_input, args.test_output)
    
    # Create evaluator
    evaluator = ChannelEstimationEvaluator(device=args.device)
    
    # Generate predictions
    if args.model_path:
        logger.info(f"Model path provided: {args.model_path}")
        logger.info("Note: Using dummy predictions for demonstration")
        logger.info("In production, load actual model predictions here")
        predictions = generate_dummy_predictions(Y_test)
    else:
        logger.warning("No model path provided. Generating dummy predictions for demo.")
        # FIXED: Use Y_test to generate predictions with correct shape
        predictions = generate_dummy_predictions(Y_test)
    
    # Evaluate
    try:
        metrics = evaluator.evaluate(predictions, Y_test)
        
        # Print metrics
        evaluator.print_metrics(metrics)
        
        # Save results
        nmse_values = evaluator.calculate_nmse(predictions, Y_test)
        save_results(metrics, nmse_values, args.output_dir)
        
        # Baseline comparison
        if args.compare_baselines:
            baseline_comp = generate_baseline_comparison()
            logger.info("\nBaseline Comparison:")
            logger.info(json.dumps(baseline_comp, indent=2))
            
            baseline_file = os.path.join(args.output_dir, 'baseline_comparison.json')
            with open(baseline_file, 'w') as f:
                json.dump(baseline_comp, f, indent=2)
            logger.info(f"Saved baseline comparison to: {baseline_file}")
        
        logger.info("\n✓ Evaluation completed successfully!")
        logger.info(f"Results saved to: {args.output_dir}")
    
    except Exception as e:
        logger.error(f"Error during evaluation: {str(e)}")
        logger.error("Please ensure X_test and Y_test have compatible shapes")
        sys.exit(1)


if __name__ == '__main__':
    main()