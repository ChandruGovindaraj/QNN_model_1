"""
Quantum Weather Whisperer — Training Script
=============================================
Trains the hybrid quantum-classical model on synthetic weather data.
Only the classical linear layer is optimized (quantum reservoir is fixed).

Usage:
    python train.py
    python train.py --epochs 50 --lr 0.01 --batch_size 16
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data_generator import prepare_dataset
from model import QuantumWeatherWhisperer, ClassicalBaseline
from quantum_reservoir import get_circuit_description

# ── Configuration ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "results"


def train_model(model, X_train, y_train, X_test, y_test, 
                epochs=30, lr=0.01, batch_size=8, model_name="quantum"):
    """
    Train the model and track metrics.
    
    Returns dict with training history and predictions.
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    history = {
        "train_loss": [],
        "test_loss": [],
        "epoch_times": [],
    }
    
    print(f"\n{'='*60}")
    print(f" Training {model_name.upper()} Model")
    print(f"{'='*60}")
    print(f" Epochs: {epochs} | LR: {lr} | Batch: {batch_size}")
    print(f" Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"{'='*60}\n")
    
    for epoch in range(epochs):
        model.train()
        epoch_start = time.time()
        epoch_losses = []
        
        # Mini-batch training
        indices = np.random.permutation(len(X_train))
        for start in range(0, len(X_train), batch_size):
            end = min(start + batch_size, len(X_train))
            batch_idx = indices[start:end]
            
            X_batch = X_train[batch_idx]
            y_batch = y_train[batch_idx]
            
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            
            epoch_losses.append(loss.item())
        
        # Evaluate on test set
        model.eval()
        with torch.no_grad():
            test_pred = model(X_test)
            test_loss = criterion(test_pred.squeeze(), y_test).item()
        
        train_loss = np.mean(epoch_losses)
        epoch_time = time.time() - epoch_start
        
        history["train_loss"].append(float(train_loss))
        history["test_loss"].append(float(test_loss))
        history["epoch_times"].append(float(epoch_time))
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} │ "
                  f"Train Loss: {train_loss:.6f} │ "
                  f"Test Loss: {test_loss:.6f} │ "
                  f"Time: {epoch_time:.1f}s")
    
    # Final predictions
    model.eval()
    with torch.no_grad():
        train_pred = model(X_train).squeeze().numpy()
        test_pred = model(X_test).squeeze().numpy()
    
    return {
        "history": history,
        "train_predictions": train_pred.tolist(),
        "test_predictions": test_pred.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Quantum Weather Whisperer")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    args = parser.parse_args()
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # ── Step 1: Prepare Data ──────────────────────────────────────────────
    print("\n⚡ Preparing synthetic weather data...")
    dataset = prepare_dataset()
    
    X_train = torch.tensor(dataset["X_train"], dtype=torch.float32)
    y_train = torch.tensor(dataset["y_train"], dtype=torch.float32)
    X_test = torch.tensor(dataset["X_test"], dtype=torch.float32)
    y_test = torch.tensor(dataset["y_test"], dtype=torch.float32)
    
    # ── Step 2: Train Quantum Model ───────────────────────────────────────
    print("\n⚛️  Initializing Quantum Reservoir Model...")
    q_model = QuantumWeatherWhisperer()
    params = q_model.count_parameters()
    print(f"   Trainable params: {params['trainable']} (linear layer only)")
    print(f"   Fixed quantum params: {params['quantum_fixed']}")
    
    q_results = train_model(
        q_model, X_train, y_train, X_test, y_test,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        model_name="quantum"
    )
    
    # ── Step 3: Train Classical Baseline ──────────────────────────────────
    print("\n📊 Training Classical Baseline for comparison...")
    c_model = ClassicalBaseline()
    c_results = train_model(
        c_model, X_train, y_train, X_test, y_test,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        model_name="classical"
    )
    
    # ── Step 4: Denormalize predictions ───────────────────────────────────
    stats = dataset["stats"]
    y_min, y_max = stats["y_min"], stats["y_max"]
    
    def denorm(arr):
        return [round(v * (y_max - y_min) + y_min, 2) for v in arr]
    
    # ── Step 5: Save Results ──────────────────────────────────────────────
    results = {
        "quantum": {
            "history": q_results["history"],
            "test_predictions": denorm(q_results["test_predictions"]),
            "train_predictions": denorm(q_results["train_predictions"]),
        },
        "classical": {
            "history": c_results["history"],
            "test_predictions": denorm(c_results["test_predictions"]),
            "train_predictions": denorm(c_results["train_predictions"]),
        },
        "actual": {
            "test": denorm(dataset["y_test"].tolist()),
            "train": denorm(dataset["y_raw_train"].tolist()),
        },
        "metadata": {
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "temp_range": [y_min, y_max],
        },
        "circuit": get_circuit_description(),
    }
    
    results_path = os.path.join(OUTPUT_DIR, "training_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Save model
    torch.save(q_model.state_dict(), os.path.join(OUTPUT_DIR, "quantum_model.pth"))
    torch.save(c_model.state_dict(), os.path.join(OUTPUT_DIR, "classical_model.pth"))
    
    # ── Summary ───────────────────────────────────────────────────────────
    q_final_test = q_results["history"]["test_loss"][-1]
    c_final_test = c_results["history"]["test_loss"][-1]
    
    print(f"\n{'='*60}")
    print(f" TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f" Quantum  Test Loss: {q_final_test:.6f}")
    print(f" Classical Test Loss: {c_final_test:.6f}")
    print(f" Results saved to: {results_path}")
    print(f"{'='*60}")
    print(f"\n🌐 Open dashboard/index.html to visualize results!")


if __name__ == "__main__":
    main()
