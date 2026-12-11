
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

# Step 1: Create Bell State circuit
qc = QuantumCircuit(2, 2)

qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

# Step 2: Create simulated quantum device
simulator = AerSimulator()

# Step 3: Compile circuit for simulator
compiled_circuit = transpile(qc, simulator)

# Step 4: Execute circuit with 1024 shots
job = simulator.run(compiled_circuit, shots=1024)

# Step 5: Get measurement results
result = job.result()
counts = result.get_counts()

# Step 6: Calculate probabilities
total_shots = sum(counts.values())

print("PHASE 2 - QUANTUM SIMULATOR VERIFICATION")
print("----------------------------------------")

print("Simulator:", simulator.name)
print("Total shots:", total_shots)

print("\nMeasurement Counts:")
for state, count in sorted(counts.items()):
    probability = count / total_shots
    print(f"{state}: {count} ({probability:.2%})")

# Step 7: Verify results
assert total_shots == 1024
assert set(counts.keys()).issubset({"00", "11"})
assert counts.get("00", 0) > 0
assert counts.get("11", 0) > 0

print("\nPHASE 2 VERIFICATION SUCCESSFUL")
