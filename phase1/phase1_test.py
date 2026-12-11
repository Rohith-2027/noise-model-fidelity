
from qiskit import QuantumCircuit

# Create a 2-qubit, 2-classical-bit circuit
qc = QuantumCircuit(2, 2)

# Create Bell State
qc.h(0)
qc.cx(0, 1)

# Measure both qubits
qc.measure([0, 1], [0, 1])

# Verification
print("QISKIT BELL STATE VERIFICATION")
print("--------------------------------")

print("Number of qubits:", qc.num_qubits)
print("Number of classical bits:", qc.num_clbits)

print("\nCircuit:")
print(qc.draw())

print("\nGate counts:", qc.count_ops())

assert qc.num_qubits == 2
assert qc.num_clbits == 2
assert qc.count_ops()["h"] == 1
assert qc.count_ops()["cx"] == 1
assert qc.count_ops()["measure"] == 2

print("\nPHASE 1 VERIFICATION SUCCESSFUL")
