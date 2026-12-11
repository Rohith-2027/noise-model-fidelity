
import pandas as pd
from pathlib import Path

from qiskit.circuit.library import CXGate
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_experiments.library import InterleavedRB

# ---------------------------------------
# STEP 1: EXPERIMENT PARAMETERS
# ---------------------------------------

SHOTS = 1024

LENGTHS = [1, 2, 4, 8, 16, 32, 64]

NUM_SAMPLES = 10

SEED = 42

QUBITS = (0, 1)

# ---------------------------------------
# STEP 2: CREATE NOISE MODEL
# ---------------------------------------

noise_model = NoiseModel()

single_qubit_error = depolarizing_error(0.001, 1)
two_qubit_error = depolarizing_error(0.01, 2)

noise_model.add_all_qubit_quantum_error(
    single_qubit_error,
    ["sx", "x"]
)

noise_model.add_all_qubit_quantum_error(
    two_qubit_error,
    ["cx"]
)

# ---------------------------------------
# STEP 3: CREATE NOISY SIMULATOR
# ---------------------------------------

backend = AerSimulator(
    noise_model=noise_model,
    seed_simulator=SEED
)

# ---------------------------------------
# STEP 4: SELECT TARGET GATE
# ---------------------------------------

target_gate = CXGate()

# ---------------------------------------
# STEP 5: CREATE INTERLEAVED RB
# ---------------------------------------

irb_experiment = InterleavedRB(
    interleaved_element=target_gate,
    physical_qubits=QUBITS,
    lengths=LENGTHS,
    backend=backend,
    num_samples=NUM_SAMPLES,
    seed=SEED
)

# ---------------------------------------
# STEP 6: EXECUTE EXPERIMENT
# ---------------------------------------

print("PHASE 4.2 - INTERLEAVED RANDOMISED BENCHMARKING")
print("------------------------------------------------")

print("\nTarget Gate: CX (CNOT)")
print("Qubits:", QUBITS)
print("Sequence lengths:", LENGTHS)
print("Samples per length:", NUM_SAMPLES)
print("Shots per circuit:", SHOTS)

experiment_data = irb_experiment.run(
    shots=SHOTS
).block_for_results()

print("\nINTERLEAVED RB EXPERIMENT COMPLETED")

# ---------------------------------------
# STEP 7: EXTRACT ANALYSIS RESULTS
# ---------------------------------------

results = experiment_data.analysis_results(
    dataframe=True
)

print("\nINTERLEAVED RB ANALYSIS RESULTS")
print("--------------------------------")

print(results.to_string(index=False))

# ---------------------------------------
# STEP 8: EXTRACT TARGET GATE EPC
# ---------------------------------------

epc_rows = results[results["name"] == "EPC"]

if epc_rows.empty:
    raise RuntimeError("Interleaved RB EPC result was not produced.")

epc = epc_rows.iloc[0]["value"]

print("\nINTERLEAVED GATE ERROR (EPC):")
print(epc)

# ---------------------------------------
# STEP 9: SAVE CSV RESULTS
# ---------------------------------------

output_dir = Path(__file__).resolve().parent

csv_path = output_dir / "interleaved_rb_results.csv"

results.to_csv(csv_path, index=False)

print("\nResults saved:")
print(csv_path)

# ---------------------------------------
# STEP 10: SAVE DECAY GRAPH
# ---------------------------------------

figure_data = experiment_data.figure(0)

graph_path = output_dir / "interleaved_rb_decay.png"

figure_data.figure.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nInterleaved RB graph saved:")
print(graph_path)

# ---------------------------------------
# STEP 11: VERIFICATION
# ---------------------------------------

assert len(LENGTHS) == 7
assert len(results) > 0
assert not epc_rows.empty

print("\nPHASE 4.2 INTERLEAVED RB VERIFICATION SUCCESSFUL")
