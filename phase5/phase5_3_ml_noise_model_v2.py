
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from qiskit import QuantumCircuit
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

NUM_CIRCUIT_INSTANCES = 6
NOISE_SETTINGS_PER_CIRCUIT = 8

NUM_QUBITS_LIST = [2, 3]
NUM_LAYERS_LIST = [1, 2, 3, 4]

SINGLE_NOISE_RANGE = (0.001, 0.02)
CX_NOISE_RANGE = (0.005, 0.05)

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(SEED)


# --------------------------------------------------
# 2. CREATE INDEPENDENT QUANTUM CIRCUITS
# --------------------------------------------------

def create_circuit(num_qubits, num_layers, circuit_type, circuit_rng):

    qc = QuantumCircuit(num_qubits)

    if circuit_type == "ghz":

        # Layer 1: GHZ state preparation
        qc.h(0)

        for q in range(num_qubits - 1):
            qc.cx(q, q + 1)

        # Additional layers make this a GHZ-derived circuit.
        for _ in range(num_layers - 1):

            for q in range(num_qubits):
                qc.ry(
                    circuit_rng.uniform(0, 2 * np.pi), q
                )
                qc.rz(
                    circuit_rng.uniform(0, 2 * np.pi), q
                )

            for q in range(num_qubits - 1):
                qc.cx(q, q + 1)

    elif circuit_type == "random":

        for _ in range(num_layers):

            for q in range(num_qubits):
                qc.ry(
                    circuit_rng.uniform(0, 2 * np.pi), q
                )
                qc.rz(
                    circuit_rng.uniform(0, 2 * np.pi), q
                )

            for q in range(num_qubits - 1):
                qc.cx(q, q + 1)

    elif circuit_type == "rotation":

        for _ in range(num_layers):

            for q in range(num_qubits):
                qc.ry(
                    circuit_rng.uniform(0, 2 * np.pi), q
                )
                qc.rz(
                    circuit_rng.uniform(0, 2 * np.pi), q
                )

            for q in range(num_qubits - 1):
                qc.cx(q, q + 1)

    return qc


# --------------------------------------------------
# 3. CALCULATE EXACT SIMULATED FIDELITY
# --------------------------------------------------

def calculate_fidelity(qc, p_single, p_cx):

    noise_model = NoiseModel()

    single_error = depolarizing_error(p_single, 1)
    cx_error = depolarizing_error(p_cx, 2)

    noise_model.add_all_qubit_quantum_error(
        single_error, ["h", "ry", "rz"]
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

    noisy_density_matrix = result.data(0)["density_matrix"]

    fidelity = state_fidelity(
        ideal_state,
        noisy_density_matrix
    )

    return float(fidelity)


# --------------------------------------------------
# 4. GENERATE DATASET
# --------------------------------------------------

print("Generating quantum circuit dataset...")

records = []
circuit_id = 0

circuit_types = ["ghz", "random", "rotation"]

for circuit_type in circuit_types:

    for num_qubits in NUM_QUBITS_LIST:

        for num_layers in NUM_LAYERS_LIST:

            for instance in range(NUM_CIRCUIT_INSTANCES):

                circuit_id += 1

                circuit_rng = np.random.default_rng(
                    SEED + circuit_id
                )

                qc = create_circuit(
                    num_qubits,
                    num_layers,
                    circuit_type,
                    circuit_rng
                )

                gate_counts = qc.count_ops()

                num_single_qubit_gates = sum(
                    gate_counts.get(gate, 0)
                    for gate in ["h", "ry", "rz"]
                )

                num_cx_gates = gate_counts.get("cx", 0)

                num_gates = sum(gate_counts.values())

                circuit_depth = qc.depth()

                # Multiple noise configurations for each
                # independently generated circuit.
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

                        "circuit_type": circuit_type,

                        "num_qubits": num_qubits,

                        "num_layers": num_layers,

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
                f"Completed {circuit_type}, "
                f"{num_qubits} qubits, "
                f"{num_layers} layers"
            )


df = pd.DataFrame(records)

dataset_path = os.path.join(
    OUTPUT_DIR,
    "phase5_3_ml_dataset_v2.csv"
)

df.to_csv(dataset_path, index=False)


# --------------------------------------------------
# 5. PREPARE FEATURES AND TARGET
# --------------------------------------------------

# circuit_id is used only for grouping.
# It is NOT given to the ML model.

feature_columns = [
    "num_qubits",
    "num_layers",
    "circuit_depth",
    "num_gates",
    "num_single_qubit_gates",
    "num_cx_gates",
    "single_qubit_noise",
    "cx_noise"
]

X = df[feature_columns].copy()

# One-hot encode circuit type.
X = pd.concat(
    [
        X,
        pd.get_dummies(
            df["circuit_type"],
            prefix="type",
            dtype=int
        )
    ],
    axis=1
)

y = df["actual_fidelity"]

groups = df["circuit_id"]


# --------------------------------------------------
# 6. GROUP-BASED TRAIN / TEST SPLIT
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

# Verify that no circuit appears in both sets.
assert train_groups.isdisjoint(test_groups)

print("\nDataset information")
print("-------------------")
print("Total samples:", len(df))
print("Unique circuits:", df["circuit_id"].nunique())
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training circuits:", len(train_groups))
print("Testing circuits:", len(test_groups))
print("Shared circuits:", len(train_groups & test_groups))


# --------------------------------------------------
# 7. TRAIN GRADIENT BOOSTING MODEL
# --------------------------------------------------

model = GradientBoostingRegressor(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=3,
    random_state=SEED
)

print("\nTraining Gradient Boosting model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)


# --------------------------------------------------
# 8. EVALUATE MODEL
# --------------------------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(
    y_test,
    predictions
)

print("\nMODEL EVALUATION")
print("----------------")
print(f"MAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R2   : {r2:.6f}")


# --------------------------------------------------
# 9. SAVE PREDICTIONS
# --------------------------------------------------

prediction_df = pd.DataFrame({

    "circuit_id": df.iloc[test_indices]["circuit_id"].values,

    "circuit_type":
        df.iloc[test_indices]["circuit_type"].values,

    "actual_fidelity": y_test.values,

    "predicted_fidelity": predictions,

    "absolute_error": np.abs(
        y_test.values - predictions
    )
})

prediction_path = os.path.join(
    OUTPUT_DIR,
    "phase5_3_ml_predictions_v2.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


# --------------------------------------------------
# 10. SAVE TRAINED MODEL
# --------------------------------------------------

model_path = os.path.join(
    OUTPUT_DIR,
    "phase5_3_gradient_boosting_model_v2.pkl"
)

joblib.dump(model, model_path)


# --------------------------------------------------
# 11. SAVE FEATURE IMPORTANCE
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
    "phase5_3_feature_importance_v2.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)


# --------------------------------------------------
# 12. PLOT PREDICTED VS ACTUAL FIDELITY
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.7
)

minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual Fidelity")
plt.ylabel("Predicted Fidelity")

plt.title(
    "ML Model: Predicted vs Actual Fidelity"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

graph_path = os.path.join(
    OUTPUT_DIR,
    "phase5_3_prediction_comparison_v2.png"
)

plt.savefig(graph_path, dpi=300)

plt.show()


# --------------------------------------------------
# 13. VERIFICATION
# --------------------------------------------------

assert len(df) == (
    len(circuit_types)
    * len(NUM_QUBITS_LIST)
    * len(NUM_LAYERS_LIST)
    * NUM_CIRCUIT_INSTANCES
    * NOISE_SETTINGS_PER_CIRCUIT
)

assert df["circuit_id"].nunique() == (
    len(circuit_types)
    * len(NUM_QUBITS_LIST)
    * len(NUM_LAYERS_LIST)
    * NUM_CIRCUIT_INSTANCES
)

assert df["actual_fidelity"].between(0, 1).all()

assert len(prediction_df) == len(test_indices)

assert train_groups.isdisjoint(test_groups)

assert os.path.exists(dataset_path)
assert os.path.exists(prediction_path)
assert os.path.exists(model_path)
assert os.path.exists(importance_path)
assert os.path.exists(graph_path)

print("\nGenerated files:")
print(dataset_path)
print(prediction_path)
print(model_path)
print(importance_path)
print(graph_path)

print("\nPHASE 5.3 V2 VERIFICATION SUCCESSFUL")
