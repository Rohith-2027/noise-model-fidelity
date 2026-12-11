
import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RZZGate
from qiskit_aer import AerSimulator

# ---------------------------------------
# STEP 1: DEVICE PARAMETERS
# ---------------------------------------

PHI = 0.10
SHOTS = 1024

# ---------------------------------------
# STEP 2: CREATE IDEAL CIRCUIT
# ---------------------------------------

ideal_qc = QuantumCircuit(2, 2)

ideal_qc.h(0)
ideal_qc.h(1)

ideal_qc.h(0)
ideal_qc.h(1)

ideal_qc.measure([0, 1], [0, 1])

# ---------------------------------------
# STEP 3: CREATE ZZ CROSSTALK CIRCUIT
# ---------------------------------------

noisy_qc = QuantumCircuit(2, 2)

noisy_qc.h(0)
noisy_qc.h(1)

# Introduce unwanted ZZ interaction
noisy_qc.append(RZZGate(PHI), [0, 1])

noisy_qc.h(0)
noisy_qc.h(1)

noisy_qc.measure([0, 1], [0, 1])

# ---------------------------------------
# STEP 4: CREATE SIMULATOR
# ---------------------------------------

simulator = AerSimulator()

# ---------------------------------------
# STEP 5: TRANSPILE CIRCUITS
# ---------------------------------------

ideal_compiled = transpile(
    ideal_qc,
    simulator
)

noisy_compiled = transpile(
    noisy_qc,
    simulator
)

# ---------------------------------------
# STEP 6: EXECUTE SIMULATIONS
# ---------------------------------------

ideal_result = simulator.run(
    ideal_compiled,
    shots=SHOTS,
    seed_simulator=42
).result()

noisy_result = simulator.run(
    noisy_compiled,
    shots=SHOTS,
    seed_simulator=42
).result()

# ---------------------------------------
# STEP 7: EXTRACT RESULTS
# ---------------------------------------

ideal_counts = ideal_result.get_counts()
noisy_counts = noisy_result.get_counts()

# ---------------------------------------
# STEP 8: CALCULATE THEORETICAL VALUES
# ---------------------------------------

p00 = np.cos(PHI / 2) ** 2
p11 = np.sin(PHI / 2) ** 2

# ---------------------------------------
# STEP 9: DISPLAY RESULTS
# ---------------------------------------

print("PHASE 3.4 - ZZ CROSSTALK")
print("-------------------------")

print("\nDevice Parameters:")
print(f"ZZ interaction angle: {PHI} radians")
print(f"ZZ interaction angle: {np.degrees(PHI):.2f} degrees")
print(f"Measurement shots: {SHOTS}")

print("\nIdeal Measurement Counts:")
print(ideal_counts)

print("\nZZ Crosstalk Measurement Counts:")
print(noisy_counts)

print("\nTheoretical Probabilities:")
print(f"00: {p00 * 100:.2f}%")
print(f"01: 0.00%")
print(f"10: 0.00%")
print(f"11: {p11 * 100:.2f}%")

# ---------------------------------------
# STEP 10: EXPERIMENTAL PROBABILITIES
# ---------------------------------------

print("\nExperimental Probability Analysis:")

for state in ["00", "01", "10", "11"]:
    probability = noisy_counts.get(state, 0) / SHOTS
    print(f"{state}: {probability * 100:.2f}%")

# ---------------------------------------
# STEP 11: VERIFICATION
# ---------------------------------------

assert sum(ideal_counts.values()) == SHOTS
assert sum(noisy_counts.values()) == SHOTS

assert ideal_counts.get("00", 0) == SHOTS

assert set(noisy_counts.keys()).issubset(
    {"00", "11"}
)

print("\nPHASE 3.4 VERIFICATION SUCCESSFUL")
