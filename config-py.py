"""
config.py - Configuration management module
Handles all configuration parameters for the project
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, Any
from dataclasses import dataclass, asdict
import os


@dataclass
class DataConfig:
    """Data configuration parameters"""
    raw_data_path: str = "data/raw"
    processed_data_path: str = "data/processed"
    splits_path: str = "data/splits"
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    random_seed: int = 42
    batch_size: int = 32
    num_workers: int = 4
    dataset_type: str = "COST_2100"  # COST_2100, CDL-A, CDL-B, CDL-C
    mimo_size: tuple = (4, 4)  # (Tx, Rx)
    num_subcarriers: int = 64
    fft_size: int = 64


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    model_type: str = "DNN"  # DNN, CNN, RNN, Transformer, ResNet
    input_size: int = 256
    output_size: int = 256
    hidden_size: int = 128
    num_layers: int = 3
    dropout: float = 0.2
    activation: str = "relu"
    use_batch_norm: bool = True
    use_skip_connection: bool = False
    learning_rate: float = 1e-4
    optimizer: str = "adam"  # adam, sgd, rmsprop
    loss_function: str = "mse"  # mse, complex_mse, mae
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0


@dataclass
class TrainingConfig:
    """Training configuration parameters"""
    num_epochs: int = 100
    batch_size: int = 32
    validation_interval: int = 5
    early_stopping_patience: int = 20
    learning_rate_scheduler: str = "cosine"  # cosine, exponential, step
    warmup_epochs: int = 5
    mixed_precision: bool = False
    distributed_training: bool = False
    gpu_ids: str = "0"  # comma-separated GPU ids
    num_gpus: int = 1
    pin_memory: bool = True
    checkpoint_dir: str = "models/saved_models"
    best_model_dir: str = "models/best_models"
    log_dir: str = "results/training_logs"


@dataclass
class EvaluationConfig:
    """Evaluation configuration parameters"""
    snr_range: tuple = (-10, 30)  # SNR range in dB
    snr_step: float = 2.0
    metrics: list = None
    compare_with_baseline: bool = True
    baseline_methods: list = None  # ['LS', 'MMSE', 'LMMSE']
    results_dir: str = "results/evaluation_results"
    plot_dir: str = "results/figures"

    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["NMSE", "BER", "MSE", "CORRELATION"]
        if self.baseline_methods is None:
            self.baseline_methods = ["LS", "MMSE"]


@dataclass
class ExperimentConfig:
    """Experiment configuration"""
    experiment_name: str = "channel_estimation_v1"
    experiment_description: str = ""
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "ml-channel-estimation"
    use_tensorboard: bool = True
    verbose: bool = True
    save_config: bool = True


class Config:
    """Main configuration class"""
    
    def __init__(self, config_path: str = None):
        """Initialize configuration"""
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.evaluation = EvaluationConfig()
        self.experiment = ExperimentConfig()
        
        if config_path:
            self.load_yaml(config_path)
    
    def load_yaml(self, config_path: str) -> None:
        """Load configuration from YAML file"""
        config_path = Path(config_path)
        if not config_path.exists():
            logging.warning(f"Config file {config_path} not found. Using defaults.")
            return
        
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        if config_dict:
            if 'data' in config_dict:
                for key, value in config_dict['data'].items():
                    if hasattr(self.data, key):
                        setattr(self.data, key, value)
            
            if 'model' in config_dict:
                for key, value in config_dict['model'].items():
                    if hasattr(self.model, key):
                        setattr(self.model, key, value)
            
            if 'training' in config_dict:
                for key, value in config_dict['training'].items():
                    if hasattr(self.training, key):
                        setattr(self.training, key, value)
            
            if 'evaluation' in config_dict:
                for key, value in config_dict['evaluation'].items():
                    if hasattr(self.evaluation, key):
                        setattr(self.evaluation, key, value)
            
            if 'experiment' in config_dict:
                for key, value in config_dict['experiment'].items():
                    if hasattr(self.experiment, key):
                        setattr(self.experiment, key, value)
    
    def save_yaml(self, save_path: str) -> None:
        """Save configuration to YAML file"""
        config_dict = {
            'data': asdict(self.data),
            'model': asdict(self.model),
            'training': asdict(self.training),
            'evaluation': asdict(self.evaluation),
            'experiment': asdict(self.experiment),
        }
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    def get_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary"""
        return {
            'data': asdict(self.data),
            'model': asdict(self.model),
            'training': asdict(self.training),
            'evaluation': asdict(self.evaluation),
            'experiment': asdict(self.experiment),
        }
    
    def __repr__(self) -> str:
        """String representation of configuration"""
        config_str = "Configuration:\n"
        config_dict = self.get_dict()
        for section, params in config_dict.items():
            config_str += f"\n{section.upper()}:\n"
            for key, value in params.items():
                config_str += f"  {key}: {value}\n"
        return config_str


# Global configuration instance
_global_config = None


def get_config(config_path: str = None) -> Config:
    """Get global configuration instance"""
    global _global_config
    if _global_config is None:
        _global_config = Config(config_path)
    return _global_config


def load_config(config_path: str) -> Config:
    """Load configuration and set as global"""
    global _global_config
    _global_config = Config(config_path)
    return _global_config