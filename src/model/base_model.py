"""Channel estimation model implementation"""
import torch
import torch.nn as nn

class ChannelEstimationModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.output_dim)
        )
    
    def forward(self, x):
        return self.network(x)