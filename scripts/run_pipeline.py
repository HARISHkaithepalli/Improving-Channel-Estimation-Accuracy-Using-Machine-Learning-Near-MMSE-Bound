"""
run_complete_pipeline.py - Execute complete ML channel estimation pipeline
Usage: python run_complete_pipeline.py --config config.yaml --num-samples 10000
"""

import os
import sys
import argparse
import subprocess
import logging
from pathlib import Path
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PipelineExecutor:
    """Execute complete ML channel estimation pipeline"""
    
    def __init__(self, config_path: str = None):
        """Initialize pipeline executor"""
        self.config_path = config_path or 'config.yaml'
        self.scripts_dir = 'scripts'
        self.success_count = 0
        self.failure_count = 0
    
    def log_header(self, title: str) -> None:
        """Print formatted header"""
        logger.info("\n" + "="*70)
        logger.info(f"  {title}")
        logger.info("="*70 + "\n")
    
    def run_script(self, script_name: str, args: List[str] = None) -> bool:
        """
        Run a Python script
        
        Args:
            script_name: Name of script to run
            args: Command line arguments
            
        Returns:
            True if successful, False otherwise
        """
        script_path = os.path.join(self.scripts_dir, script_name)
        
        if not os.path.exists(script_path):
            logger.error(f"Script not found: {script_path}")
            self.failure_count += 1
            return False
        
        cmd = [sys.executable, script_path]
        if args:
            cmd.extend(args)
        
        logger.info(f"Running: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=False)
            logger.info(f"✓ {script_name} completed successfully")
            self.success_count += 1
            return True
        
        except subprocess.CalledProcessError as e:
            logger.error(f"✗ {script_name} failed with error: {e}")
            self.failure_count += 1
            return False
        
        except Exception as e:
            logger.error(f"✗ Error running {script_name}: {e}")
            self.failure_count += 1
            return False
    
    def step_1_generate_data(self, num_samples: int = 10000, 
                            snr_min: float = -5, snr_max: float = 20) -> bool:
        """Generate synthetic channel data"""
        self.log_header("STEP 1: DATA GENERATION")
        
        logger.info(f"Generating {num_samples} synthetic channel samples...")
        logger.info(f"SNR range: {snr_min} to {snr_max} dB")
        
        args = [
            '--num-samples', str(num_samples),
            '--snr-min', str(snr_min),
            '--snr-max', str(snr_max),
            '--output-dir', 'data/raw'
        ]
        
        success = self.run_script('generate_data.py', args)
        
        if success:
            logger.info("Data generation completed.")
            logger.info("Output files:")
            logger.info("  - data/raw/channel_data.npz")
            logger.info("  - data/raw/channel_multisnr.npz")
        
        return success
    
    def step_2_preprocess_data(self, normalize: bool = True) -> bool:
        """Preprocess and normalize data"""
        self.log_header("STEP 2: DATA PREPROCESSING")
        
        logger.info("Preprocessing raw channel data...")
        logger.info("Tasks:")
        logger.info("  - Loading raw data")
        logger.info("  - Normalizing with StandardScaler")
        logger.info("  - Splitting into train/val/test (80/10/10)")
        
        args = [
            '--input', 'data/raw/channel_data.npz',
            '--output', 'data/processed/'
        ]
        
        if normalize:
            args.append('--normalize')
        
        success = self.run_script('preprocess_data.py', args)
        
        if success:
            logger.info("Data preprocessing completed.")
            logger.info("Output files:")
            logger.info("  - data/processed/X_train.npy")
            logger.info("  - data/processed/Y_train.npy")
            logger.info("  - data/processed/X_val.npy")
            logger.info("  - data/processed/Y_val.npy")
            logger.info("  - data/processed/X_test.npy")
            logger.info("  - data/processed/Y_test.npy")
            logger.info("  - data/processed/scalers.pkl")
            logger.info("  - data/processed/metadata.json")
        
        return success
    
    def step_3_split_dataset(self) -> bool:
        """Split dataset (optional - already done in preprocess)"""
        self.log_header("STEP 3: DATASET SPLITTING (OPTIONAL)")
        
        logger.info("Note: Dataset splitting is already included in preprocessing.")
        logger.info("Running split_dataset.py for verification...")
        
        args = [
            '--input', 'data/processed/',
            '--output', 'data/splits/'
        ]
        
        success = self.run_script('split_dataset.py', args)
        
        if success:
            logger.info("Dataset splitting completed.")
        
        return success
    
    def step_4_train_model(self, config_path: str = None) -> bool:
        """Train the model"""
        self.log_header("STEP 4: MODEL TRAINING")
        
        config = config_path or self.config_path
        logger.info(f"Training model with config: {config}")
        logger.info("This step may take several minutes...")
        
        args = [
            '--config', config,
            '--device', 'cuda'
        ]
        
        success = self.run_script('train.py', args)
        
        if success:
            logger.info("Model training completed.")
            logger.info("Output files:")
            logger.info("  - models/saved_models/checkpoint_*.pt")
            logger.info("  - models/best_models/best_model.pt")
            logger.info("  - results/training_logs/train.log")
        
        return success
    
    def step_5_evaluate_model(self) -> bool:
        """Evaluate trained model"""
        self.log_header("STEP 5: MODEL EVALUATION")
        
        logger.info("Evaluating model on test set...")
        logger.info("Calculating metrics: NMSE, MAE, MSE, Correlation")
        
        args = [
            '--model-path', 'models/best_models/best_model.pt',
            '--test-input', 'data/processed/X_test.npy',
            '--test-output', 'data/processed/Y_test.npy',
            '--output-dir', 'results/evaluation_results/'
        ]
        
        success = self.run_script('evaluate.py', args)
        
        if success:
            logger.info("Model evaluation completed.")
            logger.info("Output files:")
            logger.info("  - results/evaluation_results/metrics.json")
            logger.info("  - results/evaluation_results/nmse_values.npy")
        
        return success
    
    def step_6_visualize_results(self, demo: bool = False) -> bool:
        """Visualize results"""
        self.log_header("STEP 6: RESULTS VISUALIZATION")
        
        logger.info("Generating visualization plots...")
        logger.info("Plots to be created:")
        logger.info("  - Training loss curves")
        logger.info("  - NMSE vs SNR comparison")
        logger.info("  - BER vs SNR curves")
        logger.info("  - Error distributions")
        logger.info("  - Channel estimation samples")
        
        args = ['--output-dir', 'results/figures/']
        
        if demo:
            logger.info("Using demo mode (no training logs required)")
            args.append('--demo')
        else:
            args.extend(['--log-dir', 'results/training_logs/'])
        
        success = self.run_script('plot_results.py', args)
        
        if success:
            logger.info("Visualization completed.")
            logger.info("Output files in: results/figures/")
            logger.info("  - training_curves.png")
            logger.info("  - nmse_vs_snr.png")
            logger.info("  - ber_vs_snr.png")
            logger.info("  - error_distribution.png")
            logger.info("  - channel_estimation_samples.png")
        
        return success
    
    def run_complete_pipeline(self, num_samples: int = 10000,
                             skip_training: bool = False,
                             demo_mode: bool = False) -> bool:
        """
        Run complete ML pipeline
        
        Args:
            num_samples: Number of samples to generate
            skip_training: Skip training step
            demo_mode: Use demo mode for visualization
            
        Returns:
            True if all steps successful, False otherwise
        """
        logger.info("\n" + "#"*70)
        logger.info("#  ML CHANNEL ESTIMATION - COMPLETE PIPELINE")
        logger.info("#"*70)
        
        steps = []
        
        # Step 1: Generate Data
        logger.info("\n[1/6] Generating synthetic channel data...")
        if not self.step_1_generate_data(num_samples):
            logger.error("Data generation failed. Stopping pipeline.")
            return False
        
        # Step 2: Preprocess Data
        logger.info("\n[2/6] Preprocessing data...")
        if not self.step_2_preprocess_data():
            logger.error("Data preprocessing failed. Stopping pipeline.")
            return False
        
        # Step 3: Split Dataset
        logger.info("\n[3/6] Splitting dataset...")
        if not self.step_3_split_dataset():
            logger.warning("Dataset splitting failed (non-critical).")
        
        # Step 4: Train Model (optional)
        if not skip_training:
            logger.info("\n[4/6] Training model...")
            if not self.step_4_train_model():
                logger.warning("Model training failed. Skipping evaluation.")
                skip_training = True
            
            # Step 5: Evaluate Model
            if not skip_training:
                logger.info("\n[5/6] Evaluating model...")
                if not self.step_5_evaluate_model():
                    logger.warning("Model evaluation failed (non-critical).")
        
        # Step 6: Visualize Results
        logger.info("\n[6/6] Generating visualizations...")
        if not self.step_6_visualize_results(demo=demo_mode or skip_training):
            logger.warning("Visualization failed (non-critical).")
        
        # Summary
        self.print_summary()
        
        return True
    
    def print_summary(self) -> None:
        """Print execution summary"""
        logger.info("\n" + "="*70)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("="*70)
        logger.info(f"Successful steps: {self.success_count}")
        logger.info(f"Failed steps: {self.failure_count}")
        
        if self.failure_count == 0:
            logger.info("\n✓ PIPELINE COMPLETED SUCCESSFULLY!")
        else:
            logger.warning(f"\n⚠ Pipeline completed with {self.failure_count} failures")
        
        logger.info("\nNext steps:")
        logger.info("1. Check results in:")
        logger.info("   - data/processed/ (preprocessed data)")
        logger.info("   - models/best_models/ (trained models)")
        logger.info("   - results/evaluation_results/ (metrics)")
        logger.info("   - results/figures/ (visualizations)")
        logger.info("\n2. Review metrics.json for detailed results")
        logger.info("3. Check generated plots for performance analysis")
        logger.info("4. Compare results against MMSE baseline")
        logger.info("="*70 + "\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Execute complete ML channel estimation pipeline'
    )
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Configuration file path')
    parser.add_argument('--num-samples', type=int, default=10000,
                       help='Number of samples to generate')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip model training step')
    parser.add_argument('--demo', action='store_true',
                       help='Run in demo mode (no training logs required)')
    
    args = parser.parse_args()
    
    # Create executor
    executor = PipelineExecutor(config_path=args.config)
    
    # Run pipeline
    success = executor.run_complete_pipeline(
        num_samples=args.num_samples,
        skip_training=args.skip_training,
        demo_mode=args.demo
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()