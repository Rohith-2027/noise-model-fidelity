
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# Step 1: Create Bell State circuit
qc = QuantumCircuit(2, 2)

qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

# Step 2: Create depolarising noise model
noise_model = NoiseModel()

# Single-qubit depolarising noise
h_error = depolarizing_error(0.02, 1)

# Two-qubit depolarising noise
cx_error = depolarizing_error(0.05, 2)

# Apply noise to corresponding gates
noise_model.add_all_qubit_quantum_error(h_error, ["h"])
noise_model.add_all_qubit_quantum_error(cx_error, ["cx"])

# Step 3: Create ideal and noisy simulators
ideal_simulator = AerSimulator()
noisy_simulator = AerSimulator(noise_model=noise_model)

# Step 4: Compile circuits
ideal_circuit = transpile(qc, ideal_simulator)
noisy_circuit = transpile(qc, noisy_simulator)

# Step 5: Execute both simulations
shots = 1024

ideal_result = ideal_simulator.run(
    ideal_circuit,
    shots=shots,
    seed_simulator=42
).result()

noisy_result = noisy_simulator.run(
    noisy_circuit,
    shots=shots,
    seed_simulator=42
).result()

# Step 6: Extract measurement counts
ideal_counts = ideal_result.get_counts()
noisy_counts = noisy_result.get_counts()

# Step 7: Display results
print("PHASE 3.1 - DEPOLARISING NOISE")
print("--------------------------------")

print("\nNoise Configuration:")
print("Hadamard noise: 2%")
print("CNOT noise: 5%")

print("\nIdeal Measurement Counts:")
print(ideal_counts)

print("\nNoisy Measurement Counts:")
print(noisy_counts)

# Step 8: Calculate invalid outcomes
invalid_counts = (
    noisy_counts.get("01", 0) +
    noisy_counts.get("10", 0)
)

invalid_percentage = (invalid_counts / shots) * 100

print("\nNoise Analysis:")
print("Invalid outcomes:", invalid_counts)
print(f"Invalid outcome percentage: {invalid_percentage:.2f}%")

# Step 9: Verification
assert sum(noisy_counts.values()) == shots
assert sum(ideal_counts.values()) == shots
assert set(ideal_counts.keys()).issubset({"00", "11"})

print("\nPHASE 3.1 VERIFICATION SUCCESSFUL")
