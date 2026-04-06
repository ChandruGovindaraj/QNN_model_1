"""
Quantum Weather Whisperer — Synthetic Weather Data Generator
=============================================================
Generates realistic synthetic hourly weather data (temperature, humidity, pressure)
with natural daily cycles and correlations, then creates sliding-window datasets
for the quantum reservoir model.
"""

import numpy as np
import json
import os

# ── Configuration ──────────────────────────────────────────────────────────────
NUM_HOURS = 720          # 30 days of hourly data
WINDOW_SIZE = 3          # Past 3 hours as input
TRAIN_RATIO = 0.8
SEED = 42
OUTPUT_DIR = "results"

def generate_weather_data(num_hours: int = NUM_HOURS, seed: int = SEED) -> dict:
    """
    Generate realistic synthetic weather data.
    
    Temperature : sinusoidal daily cycle (18°C – 34°C) + noise
    Humidity    : inversely correlated with temperature (40% – 90%) + noise
    Pressure    : slow random walk around 1013 hPa
    """
    np.random.seed(seed)
    hours = np.arange(num_hours)
    
    # ── Temperature (°C) ──────────────────────────────────────────────────
    # Daily cycle: peaks at hour 14 (2 PM), lowest at hour 5 (5 AM)
    temp_base = 26 + 8 * np.sin(2 * np.pi * (hours - 9) / 24)
    # Add slow multi-day trend
    temp_trend = 2 * np.sin(2 * np.pi * hours / (24 * 7))
    # Add noise
    temp_noise = np.random.normal(0, 1.0, num_hours)
    temperature = temp_base + temp_trend + temp_noise

    # ── Humidity (%) ──────────────────────────────────────────────────────
    # Inversely related to temperature
    humidity_base = 85 - 1.5 * (temperature - 18)
    humidity_noise = np.random.normal(0, 3.0, num_hours)
    humidity = np.clip(humidity_base + humidity_noise, 30, 98)

    # ── Pressure (hPa) ────────────────────────────────────────────────────
    # Random walk with mean reversion
    pressure = np.zeros(num_hours)
    pressure[0] = 1013.0
    for i in range(1, num_hours):
        reversion = 0.02 * (1013.0 - pressure[i - 1])
        step = np.random.normal(0, 0.5)
        pressure[i] = pressure[i - 1] + reversion + step
    
    return {
        "hours": hours.tolist(),
        "temperature": np.round(temperature, 2).tolist(),
        "humidity": np.round(humidity, 2).tolist(),
        "pressure": np.round(pressure, 2).tolist(),
    }


def create_sliding_windows(data: dict, window_size: int = WINDOW_SIZE):
    """
    Create sliding windows for time-series prediction.
    
    Input  (X): [temp, humidity, pressure] for each of `window_size` past hours → flattened
    Target (y): temperature at the next hour
    
    For the quantum reservoir, we aggregate each variable across the window
    into a single scalar (mean), giving 3 input features per sample.
    """
    temp = np.array(data["temperature"])
    hum = np.array(data["humidity"])
    pres = np.array(data["pressure"])
    
    X, y = [], []
    for i in range(window_size, len(temp)):
        # Mean of past `window_size` hours for each variable
        t_mean = np.mean(temp[i - window_size:i])
        h_mean = np.mean(hum[i - window_size:i])
        p_mean = np.mean(pres[i - window_size:i])
        X.append([t_mean, h_mean, p_mean])
        y.append(temp[i])
    
    return np.array(X), np.array(y)


def normalize(X: np.ndarray, y: np.ndarray):
    """
    Min-max normalize inputs to [0, π] for angle encoding,
    and targets to [0, 1] for easier regression.
    """
    X_min, X_max = X.min(axis=0), X.max(axis=0)
    y_min, y_max = y.min(), y.max()
    
    X_norm = (X - X_min) / (X_max - X_min + 1e-8) * np.pi
    y_norm = (y - y_min) / (y_max - y_min + 1e-8)
    
    stats = {
        "X_min": X_min.tolist(),
        "X_max": X_max.tolist(),
        "y_min": float(y_min),
        "y_max": float(y_max),
    }
    return X_norm, y_norm, stats


def prepare_dataset():
    """Full pipeline: generate → window → normalize → split → save."""
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Generate raw data
    raw_data = generate_weather_data()
    
    # Save raw data for dashboard
    with open(os.path.join(OUTPUT_DIR, "raw_weather.json"), "w") as f:
        json.dump(raw_data, f, indent=2)
    print(f"✓ Generated {NUM_HOURS} hours of synthetic weather data")
    
    # Create windows
    X, y = create_sliding_windows(raw_data)
    print(f"✓ Created {len(X)} sliding-window samples (window={WINDOW_SIZE}h)")
    
    # Normalize
    X_norm, y_norm, stats = normalize(X, y)
    
    # Train/test split
    split_idx = int(len(X_norm) * TRAIN_RATIO)
    X_train, X_test = X_norm[:split_idx], X_norm[split_idx:]
    y_train, y_test = y_norm[:split_idx], y_norm[split_idx:]
    
    # Also keep un-normalized targets for evaluation
    y_raw_train, y_raw_test = y[:split_idx], y[split_idx:]
    
    print(f"✓ Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    
    # Save normalization stats
    with open(os.path.join(OUTPUT_DIR, "norm_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    
    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "y_raw_train": y_raw_train, "y_raw_test": y_raw_test,
        "stats": stats, "raw_data": raw_data,
    }


if __name__ == "__main__":
    dataset = prepare_dataset()
    
    print("\n── Sample Data ─────────────────────────────────────")
    print(f"   Input shape  : {dataset['X_train'].shape}")
    print(f"   Target shape : {dataset['y_train'].shape}")
    print(f"   Sample input : {dataset['X_train'][0].round(3)}")
    print(f"   Sample target: {dataset['y_train'][0]:.4f}")
    print(f"   Temp range   : {dataset['stats']['y_min']:.1f}°C – {dataset['stats']['y_max']:.1f}°C")
