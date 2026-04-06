"""
Quantum Weather Whisperer — 4-Qubit Quantum Reservoir
======================================================
A fixed (non-trainable) quantum circuit that maps 3 classical weather
variables into a 4-dimensional feature space via entanglement.

Architecture:
  1. Angle Encoding  : RY(input_i) on qubits 0-2, RY(mean) on qubit 3
  2. Entanglement     : Ring of CNOTs (0→1→2→3→0)
  3. Fixed Rotations  : Random RZ and RX gates (frozen, seeded)
  4. Second Entangle  : Cross-CNOTs for richer mixing
  5. Measurement      : ⟨Z⟩ on all 4 qubits → 4 real numbers in [-1, 1]
"""

import pennylane as qml
import numpy as np
import torch

# ── Configuration ──────────────────────────────────────────────────────────────
NUM_QUBITS = 4
RESERVOIR_SEED = 99      # Fixed seed for reproducible reservoir weights

# Create the PennyLane device (simulator)
dev = qml.device("default.qubit", wires=NUM_QUBITS)

# Generate fixed random reservoir parameters (NOT trainable)
_rng = np.random.RandomState(RESERVOIR_SEED)
FIXED_PARAMS = {
    "rz_layer1": _rng.uniform(0, 2 * np.pi, NUM_QUBITS),
    "rx_layer1": _rng.uniform(0, 2 * np.pi, NUM_QUBITS),
    "rz_layer2": _rng.uniform(0, 2 * np.pi, NUM_QUBITS),
    "rx_layer2": _rng.uniform(0, 2 * np.pi, NUM_QUBITS),
}


def reservoir_circuit(inputs):
    """
    The quantum reservoir circuit.
    
    Args:
        inputs: tensor of shape (3,) — normalized [temperature, humidity, pressure]
    
    Returns:
        List of 4 expectation values ⟨Z_i⟩
    """
    # ── Layer 1: Angle Encoding ───────────────────────────────────────────
    # Encode each weather variable into a separate qubit via RY rotation
    qml.RY(inputs[0], wires=0)   # Temperature
    qml.RY(inputs[1], wires=1)   # Humidity
    qml.RY(inputs[2], wires=2)   # Pressure
    # Qubit 3 gets the mean — enriches the feature space
    qml.RY((inputs[0] + inputs[1] + inputs[2]) / 3.0, wires=3)
    
    # ── Layer 2: Entanglement Ring ────────────────────────────────────────
    # Creates quantum correlations between all qubits
    qml.CNOT(wires=[0, 1])
    qml.CNOT(wires=[1, 2])
    qml.CNOT(wires=[2, 3])
    qml.CNOT(wires=[3, 0])  # Circular connection
    
    # ── Layer 3: Fixed Random Rotations (Reservoir — NOT trained) ─────────
    for i in range(NUM_QUBITS):
        qml.RZ(FIXED_PARAMS["rz_layer1"][i], wires=i)
        qml.RX(FIXED_PARAMS["rx_layer1"][i], wires=i)
    
    # ── Layer 4: Second Entanglement (Cross-connections) ──────────────────
    qml.CNOT(wires=[0, 2])
    qml.CNOT(wires=[1, 3])
    qml.CNOT(wires=[3, 1])
    qml.CNOT(wires=[2, 0])
    
    # ── Layer 5: More Fixed Rotations ─────────────────────────────────────
    for i in range(NUM_QUBITS):
        qml.RZ(FIXED_PARAMS["rz_layer2"][i], wires=i)
        qml.RX(FIXED_PARAMS["rx_layer2"][i], wires=i)
    
    # ── Measurement: Pauli-Z expectation on each qubit ────────────────────
    return [qml.expval(qml.PauliZ(i)) for i in range(NUM_QUBITS)]


# Create the QNode with PyTorch interface for automatic differentiation
qnode = qml.QNode(reservoir_circuit, dev, interface="torch")


def get_reservoir_output(inputs: torch.Tensor) -> torch.Tensor:
    """
    Process a single input sample through the quantum reservoir.
    
    Args:
        inputs: tensor of shape (3,) — [temp, humidity, pressure] normalized to [0, π]
    
    Returns:
        tensor of shape (4,) — expectation values from 4 qubits
    """
    result = qnode(inputs)
    return torch.stack(result)


def get_reservoir_batch(X: torch.Tensor) -> torch.Tensor:
    """
    Process a batch of inputs through the quantum reservoir.
    
    Args:
        X: tensor of shape (batch_size, 3)
    
    Returns:
        tensor of shape (batch_size, 4)
    """
    outputs = []
    for i in range(X.shape[0]):
        out = get_reservoir_output(X[i])
        outputs.append(out)
    return torch.stack(outputs)


def get_circuit_description() -> dict:
    """Return a JSON-serializable description of the circuit for visualization."""
    return {
        "num_qubits": NUM_QUBITS,
        "layers": [
            {
                "name": "Angle Encoding",
                "gates": [
                    {"gate": "RY", "qubit": 0, "param": "temperature"},
                    {"gate": "RY", "qubit": 1, "param": "humidity"},
                    {"gate": "RY", "qubit": 2, "param": "pressure"},
                    {"gate": "RY", "qubit": 3, "param": "mean(inputs)"},
                ],
            },
            {
                "name": "Entanglement Ring",
                "gates": [
                    {"gate": "CNOT", "control": 0, "target": 1},
                    {"gate": "CNOT", "control": 1, "target": 2},
                    {"gate": "CNOT", "control": 2, "target": 3},
                    {"gate": "CNOT", "control": 3, "target": 0},
                ],
            },
            {
                "name": "Fixed Rotations 1",
                "gates": [
                    {"gate": "RZ+RX", "qubit": i, "param": "fixed_random"}
                    for i in range(NUM_QUBITS)
                ],
            },
            {
                "name": "Cross Entanglement",
                "gates": [
                    {"gate": "CNOT", "control": 0, "target": 2},
                    {"gate": "CNOT", "control": 1, "target": 3},
                    {"gate": "CNOT", "control": 3, "target": 1},
                    {"gate": "CNOT", "control": 2, "target": 0},
                ],
            },
            {
                "name": "Fixed Rotations 2",
                "gates": [
                    {"gate": "RZ+RX", "qubit": i, "param": "fixed_random"}
                    for i in range(NUM_QUBITS)
                ],
            },
            {
                "name": "Measurement",
                "gates": [
                    {"gate": "⟨Z⟩", "qubit": i} for i in range(NUM_QUBITS)
                ],
            },
        ],
        "fixed_params": {k: v.tolist() for k, v in FIXED_PARAMS.items()},
    }


if __name__ == "__main__":
    # Quick test
    print("Quantum Reservoir — Test Run")
    print("=" * 50)
    
    test_input = torch.tensor([1.5, 0.8, 2.1], dtype=torch.float64)
    output = get_reservoir_output(test_input)
    
    print(f"Input  (3 features): {test_input.numpy()}")
    print(f"Output (4 qubits) : {output.detach().numpy()}")
    print(f"\nCircuit:\n{qml.draw(reservoir_circuit)(test_input)}")
