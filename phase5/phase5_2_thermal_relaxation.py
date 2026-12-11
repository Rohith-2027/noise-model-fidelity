
import pandas as pd
from pathlib import Path

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    thermal_relaxation_error
)

# ---------------------------------------
# STEP 1: DEVICE PARAMETERS
# ---------------------------------------

T1 = 50000       # Energy relaxation time (ns)
T2 = 70000       # Dephasing time (ns)

H_DURATION = 100    # H gate duration (ns)
CX_DURATION = 500   # CX gate duration (ns)

SHOTS = 4096
SEED = 42

# ---------------------------------------
# STEP 2: VERIFY DEVICE PARAMETERS
# ---------------------------------------

assert T1 > 0
assert T2 > 0
assert T2 <= 2 * T1

print("PHASE 5.2 - THERMAL RELAXATION NOISE MODEL")
print("------------------------------------------")

print("\nDevice Parameters:")
print(f"T1: {T1} ns ({T1 / 1000} us)")
print(f"T2: {T2} ns ({T2 / 1000} us)")
print(f"H gate duration: {H_DURATION} ns")
print(f"CX gate duration: {CX_DURATION} ns")

# ---------------------------------------
# STEP 3: CREATE THERMAL RELAXATION ERRORS
# ---------------------------------------

h_error = thermal_relaxation_error(
    T1,
    T2,
    H_DURATION
)

cx_single_qubit_error = thermal_relaxation_error(
    T1,
    T2,
    CX_DURATION
)

# Apply thermal relaxation to both qubits
cx_error = cx_single_qubit_error.tensor(
    cx_single_qubit_error
)

# ---------------------------------------
# STEP 4: CREATE NOISE MODEL
# ---------------------------------------

noise_model = NoiseModel()

noise_model.add_all_qubit_quantum_error(
    h_error,
    ["h"]
)

noise_model.add_all_qubit_quantum_error(
    cx_error,
    ["cx"]
)

print("\nThermal Noise Model:")
print(noise_model)

# ---------------------------------------
# STEP 5: CREATE AER SIMULATOR
# ---------------------------------------

backend = AerSimulator(
    method="density_matrix",
    noise_model=noise_model,
    seed_simulator=SEED
)

# ---------------------------------------
# STEP 6: CREATE IDEAL BELL STATE
# ---------------------------------------

ideal_circuit = QuantumCircuit(2)

ideal_circuit.h(0)
ideal_circuit.cx(0, 1)

ideal_state = Statevector.from_instruction(
    ideal_circuit
)

# ---------------------------------------
# STEP 7: SIMULATE NOISY BELL STATE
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
# STEP 8: CALCULATE STATE FIDELITY
# ---------------------------------------

fidelity = state_fidelity(
    ideal_state,
    noisy_density_matrix
)

infidelity = 1 - fidelity

print("\nFIDELITY ANALYSIS")
print("-----------------")

print(f"Ideal vs Noisy State Fidelity: {fidelity:.8f}")
print(f"State Infidelity: {infidelity:.8f}")

# ---------------------------------------
# STEP 9: RUN MEASUREMENT EXPERIMENT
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
    shots=SHOTS,
    seed_simulator=SEED
).result()

counts = measurement_result.get_counts()

print("\nTHERMAL NOISY BELL STATE MEASUREMENT")
print("------------------------------------")

print("Total shots:", SHOTS)
print("Measurement counts:", counts)

# ---------------------------------------
# STEP 10: SAVE RESULTS
# ---------------------------------------

output_dir = Path(__file__).resolve().parent

csv_path = (
    output_dir /
    "thermal_relaxation_model_results.csv"
)

results = pd.DataFrame([
    {
        "T1_ns": T1,
        "T2_ns": T2,
        "H_duration_ns": H_DURATION,
        "CX_duration_ns": CX_DURATION,
        "state_fidelity": fidelity,
        "state_infidelity": infidelity,
        "shots": SHOTS,
        "measurement_counts": str(counts)
    }
])

results.to_csv(csv_path, index=False)

print("\nResults saved:")
print(csv_path)

# ---------------------------------------
# STEP 11: VERIFICATION
# ---------------------------------------

assert T2 <= 2 * T1
assert 0 <= fidelity <= 1
assert 0 <= infidelity <= 1
assert fidelity < 1
assert sum(counts.values()) == SHOTS

print("\nPHASE 5.2 VERIFICATION SUCCESSFUL")
