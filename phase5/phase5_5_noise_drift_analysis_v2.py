
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SEED = 20261210  # Different from Phase 5.4

ALGORITHMS = ["ghz", "qft", "grover", "qaoa", "random"]

NUM_QUBITS_LIST = [2, 3]
COMPLEXITY_LEVELS = [1, 2, 3]

NUM_CIRCUIT_INSTANCES = 6

DRIFT_LEVELS = [1.0, 1.25, 1.5, 1.75, 2.0]

# Phase 5.4 training ranges:
# Single-qubit: 0.001 to 0.020
# CX:            0.005 to 0.050
#
# Start at half the maximum so that 2x drift
# remains inside the model's training range.

BASE_SINGLE_NOISE_RANGE = (0.001, 0.010)
BASE_CX_NOISE_RANGE = (0.005, 0.025)

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "phase5_4_algorithm_model.pkl"
)

rng = np.random.default_rng(SEED)


# --------------------------------------------------
# 2. LOAD TRAINED PHASE 5.4 MODEL
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Phase 5.4 model not found: " + MODEL_PATH
    )

model = joblib.load(MODEL_PATH)

model_features = list(model.feature_names_in_)

print("Phase 5.4 model loaded successfully.")


# --------------------------------------------------
# 3. QUANTUM ALGORITHM FUNCTIONS
# --------------------------------------------------

def apply_qft(qc, n):

    for target in range(n):

        qc.h(target)

        for control in range(target + 1, n):

            angle = np.pi / (2 ** (control - target))

            qc.cp(angle, control, target)

    for i in range(n // 2):
        qc.swap(i, n - i - 1)


def apply_grover_oracle(qc, n, target):

    for q, bit in enumerate(target):
        if bit == "0":
            qc.x(q)

    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)

    for q, bit in enumerate(target):
        if bit == "0":
            qc.x(q)


def apply_grover_diffusion(qc, n):

    for q in range(n):
        qc.h(q)
        qc.x(q)

    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)

    for q in range(n):
        qc.x(q)
        qc.h(q)


def create_algorithm_circuit(
    algorithm,
    num_qubits,
    complexity,
    circuit_rng
):

    qc = QuantumCircuit(num_qubits)

    if algorithm == "ghz":

        qc.h(0)

        for q in range(num_qubits - 1):
            qc.cx(q, q + 1)

        for _ in range(complexity - 1):

            for q in range(num_qubits):
                qc.ry(
                    circuit_rng.uniform(0, 2 * np.pi), q
                )

            for q in range(num_qubits - 1):
                qc.cx(q, q + 1)

    elif algorithm == "qft":

        for q in range(num_qubits):
            if circuit_rng.integers(0, 2):
                qc.x(q)

        for _ in range(complexity):
            apply_qft(qc, num_qubits)

    elif algorithm == "grover":

        target = "".join(
            str(circuit_rng.integers(0, 2))
            for _ in range(num_qubits)
        )

        for q in range(num_qubits):
            qc.h(q)

        for _ in range(complexity):

            apply_grover_oracle(
                qc, num_qubits, target
            )

            apply_grover_diffusion(
                qc, num_qubits
            )

    elif algorithm == "qaoa":

        gamma_values = circuit_rng.uniform(
            0.1, 1.5, complexity
        )

        beta_values = circuit_rng.uniform(
            0.1, 1.0, complexity
        )

        for q in range(num_qubits):
            qc.h(q)

        for layer in range(complexity):

            gamma = gamma_values[layer]
            beta = beta_values[layer]

            for q in range(num_qubits - 1):
                qc.rzz(2 * gamma, q, q + 1)

            for q in range(num_qubits):
                qc.rx(2 * beta, q)

    elif algorithm == "random":

        for _ in range(complexity):

            for q in range(num_qubits):

                gate_choice = circuit_rng.integers(0, 3)

                if gate_choice == 0:
                    qc.h(q)

                elif gate_choice == 1:
                    qc.ry(
                        circuit_rng.uniform(0, 2 * np.pi), q
                    )

                else:
                    qc.rz(
                        circuit_rng.uniform(0, 2 * np.pi), q
                    )

            for q in range(num_qubits - 1):
                qc.cx(q, q + 1)

    return qc


# --------------------------------------------------
# 4. PREPARE CIRCUIT
# --------------------------------------------------

def prepare_circuit(qc):

    return transpile(
        qc,
        basis_gates=["u", "cx"],
        optimization_level=0
    )


# --------------------------------------------------
# 5. SIMULATE NOISY FIDELITY
# --------------------------------------------------

def calculate_fidelity(qc, p_single, p_cx):

    noise_model = NoiseModel()

    single_error = depolarizing_error(
        p_single, 1
    )

    cx_error = depolarizing_error(
        p_cx, 2
    )

    noise_model.add_all_qubit_quantum_error(
        single_error, ["u"]
    )

    noise_model.add_all_qubit_quantum_error(
        cx_error, ["cx"]
    )

    simulator = AerSimulator(
        method="density_matrix",
        noise_model=noise_model,
        seed_simulator=SEED
    )

    ideal_state = Statevector.from_instruction(qc)

    noisy_circuit = qc.copy()
    noisy_circuit.save_density_matrix()

    result = simulator.run(noisy_circuit).result()

    noisy_state = result.data(0)["density_matrix"]

    return float(
        state_fidelity(ideal_state, noisy_state)
    )


# --------------------------------------------------
# 6. CREATE ML FEATURES
# --------------------------------------------------

def create_features(
    algorithm,
    num_qubits,
    complexity,
    qc,
    p_single,
    p_cx
):

    gate_counts = qc.count_ops()

    num_single_qubit_gates = gate_counts.get("u", 0)
    num_cx_gates = gate_counts.get("cx", 0)

    row = {

        "num_qubits": num_qubits,

        "complexity": complexity,

        "circuit_depth": qc.depth(),

        "num_gates":
            num_single_qubit_gates + num_cx_gates,

        "num_single_qubit_gates":
            num_single_qubit_gates,

        "num_cx_gates":
            num_cx_gates,

        "single_qubit_noise": p_single,

        "cx_noise": p_cx
    }

    for name in ALGORITHMS:
        row[f"algorithm_{name}"] = int(
            algorithm == name
        )

    feature_df = pd.DataFrame([row])

    return feature_df.reindex(
        columns=model_features,
        fill_value=0
    )


# --------------------------------------------------
# 7. GENERATE FRESH CIRCUITS AND TEST DRIFT
# --------------------------------------------------

print("\nStarting corrected noise drift experiment...")

records = []
circuit_id = 0

for algorithm in ALGORITHMS:

    for num_qubits in NUM_QUBITS_LIST:

        for complexity in COMPLEXITY_LEVELS:

            for instance in range(NUM_CIRCUIT_INSTANCES):

                circuit_id += 1

                # New independent random seed.
                circuit_rng = np.random.default_rng(
                    SEED + circuit_id * 100
                )

                original_circuit = create_algorithm_circuit(
                    algorithm,
                    num_qubits,
                    complexity,
                    circuit_rng
                )

                qc = prepare_circuit(original_circuit)

                # Initial noise calibration.
                base_p_single = rng.uniform(
                    *BASE_SINGLE_NOISE_RANGE
                )

                base_p_cx = rng.uniform(
                    *BASE_CX_NOISE_RANGE
                )

                # Verify that 2x drift stays within training ranges.
                assert base_p_single * 2 <= 0.020
                assert base_p_cx * 2 <= 0.050

                # Original calibration prediction.
                base_features = create_features(
                    algorithm,
                    num_qubits,
                    complexity,
                    qc,
                    base_p_single,
                    base_p_cx
                )

                stale_prediction = float(
                    model.predict(base_features)[0]
                )

                for drift_step, multiplier in enumerate(
                    DRIFT_LEVELS
                ):

                    actual_p_single = (
                        base_p_single * multiplier
                    )

                    actual_p_cx = (
                        base_p_cx * multiplier
                    )

                    # Actual simulated device fidelity.
                    actual_fidelity = calculate_fidelity(
                        qc,
                        actual_p_single,
                        actual_p_cx
                    )

                    # Prediction using old calibration.
                    stale_error = abs(
                        actual_fidelity - stale_prediction
                    )

                    # Prediction using updated calibration.
                    updated_features = create_features(
                        algorithm,
                        num_qubits,
                        complexity,
                        qc,
                        actual_p_single,
                        actual_p_cx
                    )

                    updated_prediction = float(
                        model.predict(updated_features)[0]
                    )

                    updated_error = abs(
                        actual_fidelity - updated_prediction
                    )

                    records.append({

                        "circuit_id": circuit_id,

                        "algorithm": algorithm,

                        "num_qubits": num_qubits,

                        "complexity": complexity,

                        "drift_step": drift_step,

                        "drift_multiplier": multiplier,

                        "baseline_single_noise":
                            base_p_single,

                        "baseline_cx_noise":
                            base_p_cx,

                        "actual_single_noise":
                            actual_p_single,

                        "actual_cx_noise":
                            actual_p_cx,

                        "actual_fidelity":
                            actual_fidelity,

                        "stale_prediction":
                            stale_prediction,

                        "stale_absolute_error":
                            stale_error,

                        "updated_prediction":
                            updated_prediction,

                        "updated_absolute_error":
                            updated_error
                    })

            print(
                f"Completed {algorithm}, "
                f"{num_qubits} qubits, "
                f"complexity {complexity}"
            )


df = pd.DataFrame(records)


# --------------------------------------------------
# 8. CALCULATE STALENESS METRICS
# --------------------------------------------------

summary = []

for multiplier in DRIFT_LEVELS:

    subset = df[
        df["drift_multiplier"] == multiplier
    ]

    stale_mae = mean_absolute_error(
        subset["actual_fidelity"],
        subset["stale_prediction"]
    )

    stale_rmse = np.sqrt(
        mean_squared_error(
            subset["actual_fidelity"],
            subset["stale_prediction"]
        )
    )

    updated_mae = mean_absolute_error(
        subset["actual_fidelity"],
        subset["updated_prediction"]
    )

    updated_rmse = np.sqrt(
        mean_squared_error(
            subset["actual_fidelity"],
            subset["updated_prediction"]
        )
    )

    summary.append({

        "drift_multiplier": multiplier,

        "mean_actual_fidelity":
            subset["actual_fidelity"].mean(),

        "stale_MAE": stale_mae,

        "stale_RMSE": stale_rmse,

        "updated_MAE": updated_mae,

        "updated_RMSE": updated_rmse
    })


summary_df = pd.DataFrame(summary)

print("\nCORRECTED MODEL STALENESS RESULTS")
print("---------------------------------")

print(summary_df.to_string(index=False))


# --------------------------------------------------
# 9. ALGORITHM-WISE METRICS
# --------------------------------------------------

algorithm_summary = (
    df.groupby(["algorithm", "drift_multiplier"])
    .agg(
        stale_MAE=("stale_absolute_error", "mean"),
        updated_MAE=("updated_absolute_error", "mean"),
        mean_actual_fidelity=("actual_fidelity", "mean")
    )
    .reset_index()
)

print("\nALGORITHM-WISE STALE MODEL MAE")
print("------------------------------")

print(
    algorithm_summary.pivot(
        index="algorithm",
        columns="drift_multiplier",
        values="stale_MAE"
    ).to_string()
)


# --------------------------------------------------
# 10. SAVE CSV FILES
# --------------------------------------------------

dataset_path = os.path.join(
    OUTPUT_DIR,
    "phase5_5_drift_dataset_v2.csv"
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "phase5_5_staleness_metrics_v2.csv"
)

algorithm_path = os.path.join(
    OUTPUT_DIR,
    "phase5_5_algorithm_drift_metrics_v2.csv"
)

df.to_csv(dataset_path, index=False)

summary_df.to_csv(summary_path, index=False)

algorithm_summary.to_csv(
    algorithm_path,
    index=False
)


# --------------------------------------------------
# 11. PLOT MODEL STALENESS
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    summary_df["drift_multiplier"],
    summary_df["stale_MAE"],
    marker="o",
    label="Stale model MAE"
)

plt.plot(
    summary_df["drift_multiplier"],
    summary_df["updated_MAE"],
    marker="s",
    label="Updated calibration MAE"
)

plt.xlabel("Noise Drift Multiplier")
plt.ylabel("Mean Absolute Error")

plt.title("Corrected Model Staleness Under Noise Drift")

plt.xticks(DRIFT_LEVELS)
plt.legend()
plt.grid(True)
plt.tight_layout()

staleness_graph = os.path.join(
    OUTPUT_DIR,
    "phase5_5_model_staleness_v2.png"
)

plt.savefig(staleness_graph, dpi=300)
plt.show()


# --------------------------------------------------
# 12. PLOT FIDELITY UNDER DRIFT
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    summary_df["drift_multiplier"],
    summary_df["mean_actual_fidelity"],
    marker="o"
)

plt.xlabel("Noise Drift Multiplier")
plt.ylabel("Mean Actual Fidelity")

plt.title("Quantum Algorithm Fidelity Under Noise Drift")

plt.xticks(DRIFT_LEVELS)
plt.grid(True)
plt.tight_layout()

fidelity_graph = os.path.join(
    OUTPUT_DIR,
    "phase5_5_fidelity_drift_v2.png"
)

plt.savefig(fidelity_graph, dpi=300)
plt.show()


# --------------------------------------------------
# 13. VERIFICATION
# --------------------------------------------------

expected_circuits = (
    len(ALGORITHMS)
    * len(NUM_QUBITS_LIST)
    * len(COMPLEXITY_LEVELS)
    * NUM_CIRCUIT_INSTANCES
)

expected_samples = (
    expected_circuits * len(DRIFT_LEVELS)
)

assert len(df) == expected_samples

assert df["circuit_id"].nunique() == expected_circuits

assert df["actual_fidelity"].between(0, 1).all()

assert len(summary_df) == len(DRIFT_LEVELS)

assert df["actual_single_noise"].max() <= 0.020
assert df["actual_cx_noise"].max() <= 0.050

assert np.isfinite(
    summary_df[
        ["stale_MAE", "updated_MAE", "stale_RMSE", "updated_RMSE"]
    ].to_numpy()
).all()

for path in [
    dataset_path,
    summary_path,
    algorithm_path,
    staleness_graph,
    fidelity_graph
]:
    assert os.path.exists(path)

print("\nDATASET VERIFICATION")
print("--------------------")
print("Total circuits:", df["circuit_id"].nunique())
print("Total drift simulations:", len(df))
print("Drift levels:", len(DRIFT_LEVELS))
print("Maximum single-qubit noise:", df["actual_single_noise"].max())
print("Maximum CX noise:", df["actual_cx_noise"].max())

print("\nGENERATED FILES")
print("---------------")

print(dataset_path)
print(summary_path)
print(algorithm_path)
print(staleness_graph)
print(fidelity_graph)

print("\nPHASE 5.5 V2 VERIFICATION SUCCESSFUL")
