"""
Quantum Weather Whisperer — Hybrid Quantum-Classical Model
===========================================================
Combines the quantum reservoir (4-qubit, fixed) with a trainable 
classical linear layer for temperature prediction.

Architecture:
    Input(3) → [Quantum Reservoir (fixed)] → 4 features → [Linear Layer (trained)] → 1 prediction
"""

import torch
import torch.nn as nn
import numpy as np
from quantum_reservoir import get_reservoir_output, NUM_QUBITS


class QuantumWeatherWhisperer(nn.Module):
    """
    Hybrid quantum-classical model for weather prediction.
    
    The quantum reservoir is FIXED (no trainable parameters).
    Only the classical linear layer is optimized during training.
    """
    
    def __init__(self):
        super().__init__()
        
        # Classical linear readout: maps 4 qubit measurements → 1 temperature
        self.linear = nn.Linear(NUM_QUBITS, 1)
        
        # Initialize with small weights
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the hybrid model.
        
        Args:
            x: tensor of shape (batch_size, 3) — normalized weather inputs
        
        Returns:
            tensor of shape (batch_size, 1) — predicted temperature (normalized)
        """
        batch_size = x.shape[0]
        quantum_features = []
        
        for i in range(batch_size):
            # Pass each sample through the quantum reservoir
            q_out = get_reservoir_output(x[i].double())
            quantum_features.append(q_out.float())
        
        # Stack quantum outputs: (batch_size, 4)
        quantum_features = torch.stack(quantum_features)
        
        # Classical linear layer: (batch_size, 4) → (batch_size, 1)
        prediction = self.linear(quantum_features)
        
        return prediction
    
    def predict_single(self, x: torch.Tensor) -> float:
        """Convenience method for single-sample prediction."""
        self.eval()
        with torch.no_grad():
            x = x.unsqueeze(0) if x.dim() == 1 else x
            pred = self.forward(x)
            return pred.item()
    
    def count_parameters(self) -> dict:
        """Count trainable vs total parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {
            "trainable": trainable,       # Only the linear layer: 4 weights + 1 bias = 5
            "total_classical": total,
            "quantum_fixed": 16,           # 4 qubits × 4 fixed rotation params
            "note": "Reservoir params are fixed, not counted in PyTorch"
        }


class ClassicalBaseline(nn.Module):
    """
    A simple classical baseline (no quantum) for comparison.
    Linear: 3 inputs → 1 output
    """
    
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


if __name__ == "__main__":
    print("Quantum Weather Whisperer — Model Info")
    print("=" * 50)
    
    model = QuantumWeatherWhisperer()
    params = model.count_parameters()
    
    print(f"Trainable parameters : {params['trainable']}")
    print(f"Fixed quantum params : {params['quantum_fixed']}")
    print(f"Note: {params['note']}")
    
    # Quick forward pass test
    test_input = torch.tensor([[1.5, 0.8, 2.1]], dtype=torch.float32)
    output = model(test_input)
    print(f"\nTest input  : {test_input.numpy()}")
    print(f"Test output : {output.item():.4f}")
