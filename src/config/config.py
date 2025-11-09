"""Configuration management for channel estimation model"""
import yaml
from dataclasses import dataclass

@dataclass
class Config:
    # Model parameters
    input_dim: int = 32
    hidden_dim: int = 64
    output_dim: int = 128
    
    # Training parameters
    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 100
    
    @classmethod
    def from_yaml(cls, yaml_data: dict) -> 'Config':
        return cls(**yaml_data)

def load_config(config_path: str) -> Config:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        yaml_data = yaml.safe_load(f)
    return Config.from_yaml(yaml_data)