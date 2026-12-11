
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SEED = 42

NUM_QUBITS_LIST = [2, 3]
COMPLEXITY_LEVELS = [1, 2, 3]

NUM_CIRCUIT_INSTANCES = 6
NOISE_SETTINGS_PER_CIRCUIT = 8

SINGLE_NOISE_RANGE = (0.001, 0.02)
CX_NOISE_RANGE = (0.005, 0.05)

ALGORITHMS = ["ghz", "qft", "grover", "qaoa", "random"]

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(SEED)


# --------------------------------------------------
# 2. QUANTUM ALGORITHM CIRCUITS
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

    # Convert the target bitstring to all ones.
    for q, bit in enumerate(target):
        if bit == "0":
            qc.x(q)

    # Multi-controlled phase flip.
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)

    # Restore the original bit representation.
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

        # Additional entangling layers.
        for _ in range(complexity - 1):

            for q in range(num_qubits):
                qc.ry(
                    circuit_rng.uniform(0, 2 * np.pi), q
                )

            for q in range(num_qubits - 1):
                qc.cx(q, q + 1)

    elif algorithm == "qft":

        # Random computational-basis input.
        for q in range(num_qubits):
            if circuit_rng.integers(0, 2):
                qc.x(q)

        # Apply QFT repeatedly to vary circuit depth.
        for _ in range(complexity):
            apply_qft(qc, num_qubits)

    elif algorithm == "grover":

        # Choose a random marked state.
        target = "".join(
            str(circuit_rng.integers(0, 2))
            for _ in range(num_qubits)
        )

        # Initial uniform superposition.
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

        # QAOA for a simple chain MaxCut problem.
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

            # Cost Hamiltonian.
            for q in range(num_qubits - 1):
                qc.rzz(2 * gamma, q, q + 1)

            # Mixer Hamiltonian.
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
# 3. TRANSPILATION
# --------------------------------------------------

def prepare_circuit(qc):

    return transpile(
        qc,
        basis_gates=["u", "cx"],
        optimization_level=0
    )


# --------------------------------------------------
# 4. CALCULATE EXACT FIDELITY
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
# 5. GENERATE ALGORITHM DATASET
# --------------------------------------------------

print("Generating algorithm fidelity dataset...")

records = []
circuit_id = 0

for algorithm in ALGORITHMS:

    for num_qubits in NUM_QUBITS_LIST:

        for complexity in COMPLEXITY_LEVELS:

            for instance in range(NUM_CIRCUIT_INSTANCES):

                circuit_id += 1

                circuit_rng = np.random.default_rng(
                    SEED + circuit_id
                )

                original_circuit = create_algorithm_circuit(
                    algorithm,
                    num_qubits,
                    complexity,
                    circuit_rng
                )

                qc = prepare_circuit(original_circuit)

                gate_counts = qc.count_ops()

                num_single_qubit_gates = gate_counts.get(
                    "u", 0
                )

                num_cx_gates = gate_counts.get(
                    "cx", 0
                )

                num_gates = (
                    num_single_qubit_gates + num_cx_gates
                )

                circuit_depth = qc.depth()

                for noise_index in range(
                    NOISE_SETTINGS_PER_CIRCUIT
                ):

                    p_single = rng.uniform(
                        *SINGLE_NOISE_RANGE
                    )

                    p_cx = rng.uniform(
                        *CX_NOISE_RANGE
                    )

                    actual_fidelity = calculate_fidelity(
                        qc,
                        p_single,
                        p_cx
                    )

                    records.append({

                        "circuit_id": circuit_id,

                        "algorithm": algorithm,

                        "num_qubits": num_qubits,

                        "complexity": complexity,

                        "circuit_depth": circuit_depth,

                        "num_gates": num_gates,

                        "num_single_qubit_gates":
                            num_single_qubit_gates,

                        "num_cx_gates": num_cx_gates,

                        "single_qubit_noise": p_single,

                        "cx_noise": p_cx,

                        "actual_fidelity": actual_fidelity
                    })

            print(
                f"Completed {algorithm}, "
                f"{num_qubits} qubits, "
                f"complexity {complexity}"
            )


df = pd.DataFrame(records)

dataset_path = os.path.join(
    OUTPUT_DIR,
    "phase5_4_algorithm_dataset.csv"
)

df.to_csv(dataset_path, index=False)


# --------------------------------------------------
# 6. PREPARE FEATURES
# --------------------------------------------------

feature_columns = [
    "num_qubits",
    "complexity",
    "circuit_depth",
    "num_gates",
    "num_single_qubit_gates",
    "num_cx_gates",
    "single_qubit_noise",
    "cx_noise"
]

X = df[feature_columns].copy()

algorithm_features = pd.get_dummies(
    df["algorithm"],
    prefix="algorithm",
    dtype=int
)

X = pd.concat(
    [X, algorithm_features],
    axis=1
)

y = df["actual_fidelity"]

groups = df["circuit_id"]


# --------------------------------------------------
# 7. GROUP-BASED TRAIN / TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

train_groups = set(groups.iloc[train_indices])
test_groups = set(groups.iloc[test_indices])

assert train_groups.isdisjoint(test_groups)

print("\nDATASET INFORMATION")
print("-------------------")

print("Total samples:", len(df))
print("Unique circuits:", df["circuit_id"].nunique())
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Shared circuits:", len(train_groups & test_groups))


# --------------------------------------------------
# 8. TRAIN EXPANDED ML MODEL
# --------------------------------------------------

model = GradientBoostingRegressor(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=3,
    random_state=SEED
)

print("\nTraining expanded Gradient Boosting model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)


# --------------------------------------------------
# 9. OVERALL EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(
    y_test, predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(
    y_test, predictions
)

print("\nOVERALL MODEL EVALUATION")
print("------------------------")

print(f"MAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R2   : {r2:.6f}")


# --------------------------------------------------
# 10. PER-ALGORITHM EVALUATION
# --------------------------------------------------

prediction_df = pd.DataFrame({

    "circuit_id":
        df.iloc[test_indices]["circuit_id"].values,

    "algorithm":
        df.iloc[test_indices]["algorithm"].values,

    "actual_fidelity": y_test.values,

    "predicted_fidelity": predictions
})

prediction_df["absolute_error"] = np.abs(
    prediction_df["actual_fidelity"]
    - prediction_df["predicted_fidelity"]
)

print("\nPER-ALGORITHM RESULTS")
print("---------------------")

algorithm_results = []

for algorithm in ALGORITHMS:

    subset = prediction_df[
        prediction_df["algorithm"] == algorithm
    ]

    if len(subset) == 0:
        continue

    algorithm_mae = mean_absolute_error(
        subset["actual_fidelity"],
        subset["predicted_fidelity"]
    )

    algorithm_rmse = np.sqrt(
        mean_squared_error(
            subset["actual_fidelity"],
            subset["predicted_fidelity"]
        )
    )

    algorithm_results.append({

        "algorithm": algorithm,

        "test_samples": len(subset),

        "MAE": algorithm_mae,

        "RMSE": algorithm_rmse
    })

    print(
        f"{algorithm.upper():8s} "
        f"MAE={algorithm_mae:.6f} "
        f"RMSE={algorithm_rmse:.6f}"
    )


# --------------------------------------------------
# 11. SAVE RESULTS
# --------------------------------------------------

prediction_path = os.path.join(
    OUTPUT_DIR,
    "phase5_4_algorithm_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

results_df = pd.DataFrame(algorithm_results)

results_path = os.path.join(
    OUTPUT_DIR,
    "phase5_4_algorithm_metrics.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

model_path = os.path.join(
    OUTPUT_DIR,
    "phase5_4_algorithm_model.pkl"
)

joblib.dump(model, model_path)


# --------------------------------------------------
# 12. FEATURE IMPORTANCE
# --------------------------------------------------

importance_df = pd.DataFrame({

    "feature": X.columns,

    "importance": model.feature_importances_

}).sort_values(
    by="importance",
    ascending=False
)

importance_path = os.path.join(
    OUTPUT_DIR,
    "phase5_4_feature_importance.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)


# --------------------------------------------------
# 13. PREDICTED VS ACTUAL GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 6))

for algorithm in ALGORITHMS:

    subset = prediction_df[
        prediction_df["algorithm"] == algorithm
    ]

    if len(subset) > 0:

        plt.scatter(
            subset["actual_fidelity"],
            subset["predicted_fidelity"],
            alpha=0.7,
            label=algorithm.upper()
        )

minimum = min(
    y_test.min(),
    predictions.min()
)

maximum = max(
    y_test.max(),
    predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "k--",
    label="Perfect prediction"
)

plt.xlabel("Actual Fidelity")
plt.ylabel("Predicted Fidelity")

plt.title(
    "Quantum Algorithm Fidelity: "
    "Predicted vs Actual"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

comparison_graph = os.path.join(
    OUTPUT_DIR,
    "phase5_4_prediction_comparison.png"
)

plt.savefig(
    comparison_graph,
    dpi=300
)

plt.show()


# --------------------------------------------------
# 14. ALGORITHM-WISE MAE GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["algorithm"].str.upper(),
    results_df["MAE"]
)

plt.xlabel("Quantum Algorithm")
plt.ylabel("Mean Absolute Error")

plt.title("Fidelity Prediction Error by Algorithm")

plt.grid(axis="y")
plt.tight_layout()

mae_graph = os.path.join(
    OUTPUT_DIR,
    "phase5_4_algorithm_mae.png"
)

plt.savefig(
    mae_graph,
    dpi=300
)

plt.show()


# --------------------------------------------------
# 15. VERIFICATION
# --------------------------------------------------

expected_samples = (
    len(ALGORITHMS)
    * len(NUM_QUBITS_LIST)
    * len(COMPLEXITY_LEVELS)
    * NUM_CIRCUIT_INSTANCES
    * NOISE_SETTINGS_PER_CIRCUIT
)

assert len(df) == expected_samples

assert df["circuit_id"].nunique() == (
    len(ALGORITHMS)
    * len(NUM_QUBITS_LIST)
    * len(COMPLEXITY_LEVELS)
    * NUM_CIRCUIT_INSTANCES
)

assert df["actual_fidelity"].between(0, 1).all()

assert len(prediction_df) == len(test_indices)

assert train_groups.isdisjoint(test_groups)

assert set(df["algorithm"].unique()) == set(ALGORITHMS)

for path in [
    dataset_path,
    prediction_path,
    results_path,
    model_path,
    importance_path,
    comparison_graph,
    mae_graph
]:
    assert os.path.exists(path)

print("\nGENERATED FILES")
print("---------------")

print(dataset_path)
print(prediction_path)
print(results_path)
print(model_path)
print(importance_path)
print(comparison_graph)
print(mae_graph)

print("\nPHASE 5.4 VERIFICATION SUCCESSFUL")
