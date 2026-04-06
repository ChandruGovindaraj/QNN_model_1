# ⚛️ Quantum Weather Whisperer

> Predict the next hour's temperature using a **4-qubit quantum reservoir** — where quantum mechanics meets meteorology.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![PennyLane](https://img.shields.io/badge/PennyLane-0.39-green?logo=data:image/svg+xml;base64,)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)

---

## 🌟 Overview

This project demonstrates **Quantum Reservoir Computing** for weather prediction. A fixed 4-qubit entangled quantum circuit maps weather variables into a quantum feature space, and a simple classical linear layer produces temperature predictions.

### Architecture

```
Input (3 vars)  →  Quantum Reservoir (4 qubits, fixed)  →  Linear Layer (trained)  →  Predicted Temperature
                   ├── Angle Encoding (RY gates)
                   ├── Entanglement Ring (CNOTs)
                   ├── Fixed Random Rotations (RZ, RX)
                   └── Measurement (Pauli-Z expectations)
```

**Key Insight**: The quantum reservoir has **fixed random weights** (not trained). Only 5 classical parameters (4 weights + 1 bias) are optimized. This avoids barren plateau problems and makes training fast.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

This will:
- Generate 30 days of synthetic weather data
- Train the quantum reservoir model (4-qubit simulator)
- Train a classical baseline for comparison
- Save results to `results/`

### 3. View the Dashboard

Open `dashboard/index.html` in your browser to see:
- Interactive training metrics
- Prediction vs actual temperature charts
- Quantum circuit visualization
- Error analysis

### 4. Make Predictions

```bash
python predict.py --temp 28.5 --humidity 65.0 --pressure 1013.2
```

---

## 📁 Project Structure

```
QNN/
├── data_generator.py      # Synthetic weather data generation
├── quantum_reservoir.py   # 4-qubit PennyLane circuit (fixed reservoir)
├── model.py               # Hybrid quantum-classical PyTorch model
├── train.py               # Training script with metrics export
├── predict.py             # CLI prediction interface
├── requirements.txt       # Python dependencies
├── results/               # Training outputs (auto-generated)
│   ├── training_results.json
│   ├── raw_weather.json
│   ├── norm_stats.json
│   └── *.pth              # Saved model weights
└── dashboard/             # Web visualization
    ├── index.html
    ├── style.css
    └── app.js
```

---

## ⚛️ How It Works

### 1. Data Generation
- **Temperature**: Sinusoidal daily cycle (18°C – 34°C) with weekly trends
- **Humidity**: Inversely correlated with temperature (40% – 90%)
- **Pressure**: Mean-reverting random walk around 1013 hPa
- 720 hours (30 days), sliding window of 3 hours

### 2. Quantum Reservoir
- **4 qubits** on PennyLane's `default.qubit` simulator
- **Angle encoding**: RY(temp), RY(humidity), RY(pressure), RY(mean)
- **Entanglement**: Two layers of CNOT gates (ring + cross)
- **Fixed rotations**: Random RZ and RX gates (seeded, NOT trained)
- **Output**: ⟨Z₀⟩, ⟨Z₁⟩, ⟨Z₂⟩, ⟨Z₃⟩ → 4 real numbers

### 3. Classical Readout
- `nn.Linear(4, 1)` — maps 4 quantum measurements to 1 temperature
- Only **5 trainable parameters** (4 weights + 1 bias)
- Trained with MSE loss and Adam optimizer

---

## 📊 Training Options

```bash
python train.py --epochs 50 --lr 0.005 --batch_size 16
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 30 | Number of training epochs |
| `--lr` | 0.01 | Learning rate |
| `--batch_size` | 8 | Mini-batch size |

---

## 🛠️ Technologies

- **[PennyLane](https://pennylane.ai/)** — Quantum ML framework
- **[PyTorch](https://pytorch.org/)** — Classical ML backbone
- **[Chart.js](https://www.chartjs.org/)** — Interactive dashboard charts
- **NumPy** — Numerical computing

---

## 📜 License

MIT License — feel free to use, modify, and share.
