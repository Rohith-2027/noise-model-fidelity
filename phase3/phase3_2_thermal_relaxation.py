
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error

# ---------------------------------------
# STEP 1: DEVICE PARAMETERS
# ---------------------------------------

T1 = 50000       # 50 microseconds in ns
T2 = 70000       # 70 microseconds in ns

H_DURATION = 100
CX_DURATION = 500

SHOTS = 1024

assert T2 <= 2 * T1

# ---------------------------------------
# STEP 2: CREATE BELL STATE CIRCUIT
# ---------------------------------------

qc = QuantumCircuit(2, 2)

qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

# ---------------------------------------
# STEP 3: CREATE THERMAL NOISE MODEL
# ---------------------------------------

noise_model = NoiseModel()

# Thermal relaxation error for H gate
h_error = thermal_relaxation_error(
    T1, T2, H_DURATION
)

# Thermal relaxation error for each qubit
single_qubit_cx_error = thermal_relaxation_error(
    T1, T2, CX_DURATION
)

# Apply relaxation error to both CX qubits
cx_error = single_qubit_cx_error.tensor(
    single_qubit_cx_error
)

# Attach noise to gates
noise_model.add_all_qubit_quantum_error(
    h_error, ["h"]
)

noise_model.add_all_qubit_quantum_error(
    cx_error, ["cx"]
)

# ---------------------------------------
# STEP 4: CREATE SIMULATORS
# ---------------------------------------

ideal_simulator = AerSimulator()

noisy_simulator = AerSimulator(
    noise_model=noise_model
)

# ---------------------------------------
# STEP 5: TRANSPILE CIRCUITS
# ---------------------------------------

ideal_circuit = transpile(
    qc, ideal_simulator
)

noisy_circuit = transpile(
    qc,
    basis_gates=noise_model.basis_gates
)

# ---------------------------------------
# STEP 6: EXECUTE SIMULATIONS
# ---------------------------------------

ideal_job = ideal_simulator.run(
    ideal_circuit,
    shots=SHOTS,
    seed_simulator=42
)

noisy_job = noisy_simulator.run(
    noisy_circuit,
    shots=SHOTS,
    seed_simulator=42
)

ideal_result = ideal_job.result()
noisy_result = noisy_job.result()

# ---------------------------------------
# STEP 7: EXTRACT MEASUREMENT COUNTS
# ---------------------------------------

ideal_counts = ideal_result.get_counts()
noisy_counts = noisy_result.get_counts()

# ---------------------------------------
# STEP 8: DISPLAY RESULTS
# ---------------------------------------

print("PHASE 3.2 - THERMAL RELAXATION NOISE")
print("--------------------------------------")

print("\nDevice Parameters:")
print(f"T1: {T1 / 1000} microseconds")
print(f"T2: {T2 / 1000} microseconds")
print(f"H duration: {H_DURATION} ns")
print(f"CX duration: {CX_DURATION} ns")

print("\nIdeal Measurement Counts:")
print(ideal_counts)

print("\nThermal Noise Measurement Counts:")
print(noisy_counts)

print("\nThermal Noise Analysis:")

total = sum(noisy_counts.values())

for state, count in sorted(noisy_counts.items()):
    print(f"{state}: {count} ({count / total * 100:.2f}%)")

invalid = (
    noisy_counts.get("01", 0) +
    noisy_counts.get("10", 0)
)

print("\nInvalid outcomes:", invalid)
print(f"Invalid percentage: {invalid / total * 100:.2f}%")

# ---------------------------------------
# STEP 9: VERIFICATION
# ---------------------------------------

assert sum(ideal_counts.values()) == SHOTS
assert sum(noisy_counts.values()) == SHOTS

print("\nPHASE 3.2 VERIFICATION SUCCESSFUL")
