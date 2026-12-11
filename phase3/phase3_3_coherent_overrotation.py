
import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RYGate
from qiskit.quantum_info import Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, coherent_unitary_error

# ---------------------------------------
# STEP 1: DEVICE PARAMETERS
# ---------------------------------------

THETA = np.pi / 2
EPSILON = 0.10

SHOTS = 1024

# ---------------------------------------
# STEP 2: CREATE BELL STATE CIRCUIT
# ---------------------------------------

qc = QuantumCircuit(2, 2)

qc.ry(THETA, 0)
qc.cx(0, 1)

qc.measure([0, 1], [0, 1])

# ---------------------------------------
# STEP 3: CREATE COHERENT ERROR
# ---------------------------------------

# Additional rotation applied after ideal RY gate
overrotation_gate = RYGate(EPSILON)

coherent_error = coherent_unitary_error(
    Operator(overrotation_gate)
)

# ---------------------------------------
# STEP 4: CREATE NOISE MODEL
# ---------------------------------------

noise_model = NoiseModel()

noise_model.add_all_qubit_quantum_error(
    coherent_error,
    ["ry"]
)

# ---------------------------------------
# STEP 5: CREATE SIMULATORS
# ---------------------------------------

ideal_simulator = AerSimulator()

noisy_simulator = AerSimulator(
    noise_model=noise_model
)

# ---------------------------------------
# STEP 6: TRANSPILE CIRCUITS
# ---------------------------------------

ideal_circuit = transpile(
    qc,
    ideal_simulator
)

noisy_circuit = transpile(
    qc,
    basis_gates=noise_model.basis_gates
)

# ---------------------------------------
# STEP 7: EXECUTE SIMULATIONS
# ---------------------------------------

ideal_result = ideal_simulator.run(
    ideal_circuit,
    shots=SHOTS,
    seed_simulator=42
).result()

noisy_result = noisy_simulator.run(
    noisy_circuit,
    shots=SHOTS,
    seed_simulator=42
).result()

# ---------------------------------------
# STEP 8: EXTRACT RESULTS
# ---------------------------------------

ideal_counts = ideal_result.get_counts()
noisy_counts = noisy_result.get_counts()

# ---------------------------------------
# STEP 9: DISPLAY RESULTS
# ---------------------------------------

print("PHASE 3.3 - COHERENT OVER-ROTATION")
print("------------------------------------")

print("\nDevice Parameters:")
print(f"Intended rotation: {np.degrees(THETA):.2f} degrees")
print(f"Over-rotation: {EPSILON} radians")
print(f"Over-rotation: {np.degrees(EPSILON):.2f} degrees")
print(f"Actual rotation: {np.degrees(THETA + EPSILON):.2f} degrees")

print("\nIdeal Measurement Counts:")
print(ideal_counts)

print("\nOver-Rotation Measurement Counts:")
print(noisy_counts)

# ---------------------------------------
# STEP 10: CALCULATE PROBABILITIES
# ---------------------------------------

print("\nMeasurement Probability Analysis:")

for state in ["00", "01", "10", "11"]:
    ideal_probability = ideal_counts.get(state, 0) / SHOTS
    noisy_probability = noisy_counts.get(state, 0) / SHOTS

    print(
        f"{state}: Ideal = {ideal_probability:.2%}, "
        f"Noisy = {noisy_probability:.2%}"
    )

# Theoretical probabilities for this circuit
p00 = np.cos((THETA + EPSILON) / 2) ** 2
p11 = np.sin((THETA + EPSILON) / 2) ** 2

print("\nTheoretical Noisy Probabilities:")
print(f"00: {p00:.2%}")
print(f"11: {p11:.2%}")

# ---------------------------------------
# STEP 11: VERIFICATION
# ---------------------------------------

assert sum(ideal_counts.values()) == SHOTS
assert sum(noisy_counts.values()) == SHOTS

assert set(noisy_counts.keys()).issubset({"00", "11"})

assert noisy_counts.get("11", 0) > noisy_counts.get("00", 0)

print("\nPHASE 3.3 VERIFICATION SUCCESSFUL")
