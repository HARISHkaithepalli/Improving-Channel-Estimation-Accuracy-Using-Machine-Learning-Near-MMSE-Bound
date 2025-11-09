"""
Base model architecture for channel estimation
Serves as the parent class for all model implementations
"""

import torch
import torch.nn as nn
from typing import Tuple


class BaseChannelEstimator(nn.Module):
    """Base class for channel estimation models"""
    
    def __init__(self, input_size: int, output_size: int, 
                 hidden_size: int = 128, num_layers: int = 3,
                 dropout: float = 0.2, activation: str = 'relu'):
        """
        Initialize base estimator
        
        Args:
            input_size: Size of input (pilot signals)
            output_size: Size of output (estimated channel)
            hidden_size: Size of hidden layers
            num_layers: Number of layers
            dropout: Dropout rate
            activation: Activation function
        """
        super(BaseChannelEstimator, self).__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.activation = activation
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        raise NotImplementedError("Subclasses must implement forward method")
    
    def get_num_parameters(self) -> int:
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def reset_parameters(self) -> None:
        """Reset model parameters"""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity=self.activation)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def print_model_info(self) -> None:
        """Print model architecture information"""
        print(f"Model: {self.__class__.__name__}")
        print(f"Input size: {self.input_size}")
        print(f"Output size: {self.output_size}")
        print(f"Hidden size: {self.hidden_size}")
        print(f"Number of layers: {self.num_layers}")
        print(f"Total parameters: {self.get_num_parameters():,}")
    
    @staticmethod
    def get_activation(activation: str) -> nn.Module:
        """Get activation function"""
        activations = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.1),
            'elu': nn.ELU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'gelu': nn.GELU(),
        }
        
        if activation.lower() not in activations:
            raise ValueError(f"Unknown activation: {activation}")
        
        return activations[activation.lower()]


class DNNChannelEstimator(BaseChannelEstimator):
    """Deep Neural Network for channel estimation"""
    
    def __init__(self, input_size: int, output_size: int,
                 hidden_size: int = 128, num_layers: int = 3,
                 dropout: float = 0.2, activation: str = 'relu',
                 use_batch_norm: bool = True):
        """Initialize DNN estimator"""
        super(DNNChannelEstimator, self).__init__(
            input_size, output_size, hidden_size, num_layers, dropout, activation
        )
        
        self.use_batch_norm = use_batch_norm
        
        # Build layers
        layers = []
        in_features = input_size
        
        for i in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_size))
            
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))
            
            layers.append(self.get_activation(activation))
            layers.append(nn.Dropout(dropout))
            
            in_features = hidden_size
        
        # Output layer
        layers.append(nn.Linear(in_features, output_size))
        
        self.model = nn.Sequential(*layers)
        self.reset_parameters()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.model(x)


class CNNChannelEstimator(BaseChannelEstimator):
    """Convolutional Neural Network for channel estimation"""
    
    def __init__(self, input_size: int, output_size: int,
                 hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.2, activation: str = 'relu',
                 use_batch_norm: bool = True):
        """Initialize CNN estimator"""
        super(CNNChannelEstimator, self).__init__(
            input_size, output_size, hidden_size, num_layers, dropout, activation
        )
        
        self.use_batch_norm = use_batch_norm
        
        # CNN layers
        cnn_layers = []
        in_channels = 1
        
        for i in range(num_layers):
            cnn_layers.append(
                nn.Conv1d(in_channels, hidden_size, kernel_size=3, 
                         padding=1, stride=1)
            )
            
            if use_batch_norm:
                cnn_layers.append(nn.BatchNorm1d(hidden_size))
            
            cnn_layers.append(self.get_activation(activation))
            cnn_layers.append(nn.Dropout(dropout))
            cnn_layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
            
            in_channels = hidden_size
        
        self.cnn = nn.Sequential(*cnn_layers)
        
        # Calculate flattened size (approximate)
        self.fc_input_size = hidden_size * (input_size // (2 ** num_layers))
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_size, hidden_size),
            self.get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )
        
        self.reset_parameters()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        # Add channel dimension if needed
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x