"""
Quantum Weather Whisperer — Prediction / Inference
====================================================
Load a trained model and predict the next hour's temperature
from 3 hours of weather data.

Usage:
    python predict.py --temp 28.5 --humidity 65.0 --pressure 1013.2
"""

import argparse
import json
import os
import torch
import numpy as np

from model import QuantumWeatherWhisperer


def load_model(model_path="results/quantum_model.pth"):
    """Load the trained quantum model."""
    model = QuantumWeatherWhisperer()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model


def normalize_input(temp, humidity, pressure, stats_path="results/norm_stats.json"):
    """Normalize inputs using saved statistics."""
    with open(stats_path) as f:
        stats = json.load(f)
    
    X = np.array([[temp, humidity, pressure]])
    X_min = np.array(stats["X_min"])
    X_max = np.array(stats["X_max"])
    
    X_norm = (X - X_min) / (X_max - X_min + 1e-8) * np.pi
    return torch.tensor(X_norm, dtype=torch.float32), stats


def denormalize_output(pred, stats):
    """Convert normalized prediction back to temperature (°C)."""
    return pred * (stats["y_max"] - stats["y_min"]) + stats["y_min"]


def predict(temp, humidity, pressure):
    """
    Predict next hour's temperature.
    
    Args:
        temp: Average temperature over past 3 hours (°C)
        humidity: Average humidity over past 3 hours (%)
        pressure: Average pressure over past 3 hours (hPa)
    
    Returns:
        Predicted temperature (°C)
    """
    model = load_model()
    X_norm, stats = normalize_input(temp, humidity, pressure)
    
    with torch.no_grad():
        pred_norm = model(X_norm).item()
    
    pred_temp = denormalize_output(pred_norm, stats)
    return round(pred_temp, 2)


def main():
    parser = argparse.ArgumentParser(description="Predict next hour's temperature")
    parser.add_argument("--temp", type=float, required=True, 
                        help="Avg temperature over past 3 hours (°C)")
    parser.add_argument("--humidity", type=float, required=True,
                        help="Avg humidity over past 3 hours (%%)")
    parser.add_argument("--pressure", type=float, required=True,
                        help="Avg pressure over past 3 hours (hPa)")
    args = parser.parse_args()
    
    print("\n⚛️  Quantum Weather Whisperer — Prediction")
    print("=" * 50)
    print(f"  Input:")
    print(f"    Temperature : {args.temp}°C")
    print(f"    Humidity    : {args.humidity}%")
    print(f"    Pressure    : {args.pressure} hPa")
    
    predicted = predict(args.temp, args.humidity, args.pressure)
    
    print(f"\n  🔮 Predicted next-hour temperature: {predicted}°C")
    print("=" * 50)


if __name__ == "__main__":
    main()
