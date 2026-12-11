
import numpy as np
import pandas as pd
from pathlib import Path

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# ---------------------------------------
# STEP 1: RB EXPERIMENT RESULT
# ---------------------------------------

# Measured CX EPC from Phase 4.2 Interleaved RB
CX_EPC = 0.00735

# Two-qubit system dimension
NUM_QUBITS = 2
DIMENSION = 2 ** NUM_QUBITS

SHOTS = 4096
SEED = 42

# ---------------------------------------
# STEP 2: CONVERT EPC TO DEPOLARISING
# PARAMETER
# ---------------------------------------

# EPC = p * (d - 1) / d
depolarising_parameter = (
    CX_EPC * DIMENSION / (DIMENSION - 1)
)

print("PHASE 5.1 - RB-DERIVED DEPOLARISING MODEL")
print("------------------------------------------")

print("\nRB Calibration:")
print("CX EPC:", CX_EPC)
print("System dimension:", DIMENSION)

print("\nCalculated Depolarising Parameter:")
print(f"p = {depolarising_parameter:.6f}")

# ---------------------------------------
# STEP 3: CREATE RB-DERIVED NOISE MODEL
# ---------------------------------------

noise_model = NoiseModel()

cx_error = depolarizing_error(
    depolarising_parameter,
    NUM_QUBITS
)

noise_model.add_all_qubit_quantum_error(
    cx_error,
    ["cx"]
)

print("\nNoise Model:")
print(noise_model)

# ---------------------------------------
# STEP 4: CREATE NOISY AER SIMULATOR
# ---------------------------------------

backend = AerSimulator(
    method="density_matrix",
    noise_model=noise_model,
    seed_simulator=SEED
)

# ---------------------------------------
# STEP 5: CREATE IDEAL BELL STATE
# ---------------------------------------

ideal_circuit = QuantumCircuit(2)

ideal_circuit.h(0)
ideal_circuit.cx(0, 1)

ideal_state = Statevector.from_instruction(
    ideal_circuit
)

# ---------------------------------------
# STEP 6: SIMULATE NOISY BELL STATE
# ---------------------------------------

noisy_circuit = QuantumCircuit(2)

noisy_circuit.h(0)
noisy_circuit.cx(0, 1)

noisy_circuit.save_density_matrix()

compiled_circuit = transpile(
    noisy_circuit,
    backend
)

result = backend.run(
    compiled_circuit,
    shots=1
).result()

noisy_density_matrix = result.data(0)["density_matrix"]

# ---------------------------------------
# STEP 7: CALCULATE STATE FIDELITY
# ---------------------------------------

fidelity = state_fidelity(
    ideal_state,
    noisy_density_matrix
)

expected_fidelity = 1 - CX_EPC

print("\nFIDELITY ANALYSIS")
print("-----------------")

print(f"Ideal vs Noisy State Fidelity: {fidelity:.6f}")
print(f"Theoretical Expected Fidelity: {expected_fidelity:.6f}")
print(f"State Infidelity: {1 - fidelity:.6f}")

# ---------------------------------------
# STEP 8: MEASUREMENT COUNTS
# ---------------------------------------

measurement_circuit = QuantumCircuit(2, 2)

measurement_circuit.h(0)
measurement_circuit.cx(0, 1)

measurement_circuit.measure([0, 1], [0, 1])

compiled_measurement = transpile(
    measurement_circuit,
    backend
)

measurement_result = backend.run(
    compiled_measurement,
    shots=SHOTS
).result()

counts = measurement_result.get_counts()

print("\nNOISY BELL STATE MEASUREMENT")
print("----------------------------")

print("Total shots:", SHOTS)
print("Measurement counts:", counts)

# ---------------------------------------
# STEP 9: SAVE EXPERIMENT RESULTS
# ---------------------------------------

output_dir = Path(__file__).resolve().parent

csv_path = output_dir / "rb_depolarising_model_results.csv"

results = pd.DataFrame([
    {
        "CX_EPC": CX_EPC,
        "depolarising_parameter": depolarising_parameter,
        "ideal_noisy_state_fidelity": fidelity,
        "expected_fidelity": expected_fidelity,
        "state_infidelity": 1 - fidelity,
        "shots": SHOTS
    }
])

results.to_csv(csv_path, index=False)

print("\nResults saved:")
print(csv_path)

# ---------------------------------------
# STEP 10: VERIFICATION
# ---------------------------------------

assert 0 < depolarising_parameter < 1
assert 0 <= fidelity <= 1
assert abs(fidelity - expected_fidelity) < 1e-6
assert sum(counts.values()) == SHOTS

print("\nPHASE 5.1 VERIFICATION SUCCESSFUL")
