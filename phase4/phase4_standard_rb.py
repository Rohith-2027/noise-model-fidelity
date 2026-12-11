
import pandas as pd
from pathlib import Path

from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_experiments.library import StandardRB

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

backend = AerSimulator(noise_model=noise_model)

# ---------------------------------------
# STEP 4: CREATE STANDARD RB EXPERIMENT
# ---------------------------------------

rb_experiment = StandardRB(
    physical_qubits=QUBITS,
    lengths=LENGTHS,
    backend=backend,
    num_samples=NUM_SAMPLES,
    seed=SEED
)

# ---------------------------------------
# STEP 5: EXECUTE RB EXPERIMENT
# ---------------------------------------

print("PHASE 4 - STANDARD RANDOMISED BENCHMARKING")
print("------------------------------------------")

print("\nQubits:", QUBITS)
print("Sequence lengths:", LENGTHS)
print("Samples per length:", NUM_SAMPLES)
print("Shots per circuit:", SHOTS)

experiment_data = rb_experiment.run(
    shots=SHOTS
).block_for_results()

print("\nSTANDARD RB EXPERIMENT COMPLETED")

# ---------------------------------------
# STEP 6: EXTRACT ANALYSIS RESULTS
# ---------------------------------------

results = experiment_data.analysis_results(
    dataframe=True
)

print("\nRB ANALYSIS RESULTS")
print("-------------------")

print(results.to_string(index=False))

# ---------------------------------------
# STEP 7: EXTRACT EPC
# ---------------------------------------

epc_rows = results[results["name"] == "EPC"]

if epc_rows.empty:
    raise RuntimeError("EPC result was not produced.")

epc = epc_rows.iloc[0]["value"]

print("\nERROR PER CLIFFORD (EPC):")
print(epc)

# ---------------------------------------
# STEP 8: SAVE CSV RESULTS
# ---------------------------------------

output_dir = Path(__file__).resolve().parent

csv_path = output_dir / "standard_rb_results.csv"

results.to_csv(csv_path, index=False)

print("\nResults saved:")
print(csv_path)

# ---------------------------------------
# STEP 9: SAVE RB DECAY GRAPH
# ---------------------------------------

figure_data = experiment_data.figure(0)

graph_path = output_dir / "standard_rb_decay.png"

figure_data.figure.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nRB graph saved:")
print(graph_path)

# ---------------------------------------
# STEP 10: VERIFICATION
# ---------------------------------------

assert len(LENGTHS) == 7
assert len(results) > 0
assert not epc_rows.empty

print("\nPHASE 4 STANDARD RB VERIFICATION SUCCESSFUL")
