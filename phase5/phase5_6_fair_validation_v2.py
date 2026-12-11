
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.optimize import minimize_scalar
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    thermal_relaxation_error
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

SEED = 42

ALGORITHMS = ["ghz", "qft", "grover", "qaoa", "random"]
NUM_QUBITS_LIST = [2, 3]
COMPLEXITY_LEVELS = [1, 2, 3]

CIRCUIT_INSTANCES = 5
TEST_SIZE = 0.25

# Reference-device parameters from previous phases
REFERENCE_CX_DEPOLARISING = 0.0098

T1 = 50000
T2 = 70000

U_DURATION = 100
CX_DURATION = 500

# Previous RB result used as the starting reference
RB_INITIAL_GUESS = 0.0098

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(SEED)


# ==========================================================
# 2. CIRCUIT GENERATION
# ==========================================================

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

            apply_grover_oracle(qc, num_qubits, target)
            apply_grover_diffusion(qc, num_qubits)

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

                choice = circuit_rng.integers(0, 3)

                if choice == 0:
                    qc.h(q)

                elif choice == 1:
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


# ==========================================================
# 3. TRANSPILATION
# ==========================================================

def prepare_circuit(qc):

    return transpile(
        qc,
        basis_gates=["u", "cx"],
        optimization_level=0
    )


# ==========================================================
# 4. NOISE MODEL CREATION
# ==========================================================

def create_rb_model(p_cx):

    noise_model = NoiseModel()

    error = depolarizing_error(p_cx, 2)

    noise_model.add_all_qubit_quantum_error(
        error, ["cx"]
    )

    return noise_model


def create_thermal_model(duration_scale):

    noise_model = NoiseModel()

    u_duration = max(1, int(U_DURATION * duration_scale))
    cx_duration = max(1, int(CX_DURATION * duration_scale))

    thermal_u = thermal_relaxation_error(
        T1, T2, u_duration
    )

    thermal_cx_one = thermal_relaxation_error(
        T1, T2, cx_duration
    )

    thermal_cx = thermal_cx_one.tensor(thermal_cx_one)

    noise_model.add_all_qubit_quantum_error(
        thermal_u, ["u"]
    )

    noise_model.add_all_qubit_quantum_error(
        thermal_cx, ["cx"]
    )

    return noise_model


def create_reference_model():

    noise_model = NoiseModel()

    thermal_u = thermal_relaxation_error(
        T1, T2, U_DURATION
    )

    thermal_cx_one = thermal_relaxation_error(
        T1, T2, CX_DURATION
    )

    thermal_cx = thermal_cx_one.tensor(thermal_cx_one)

    cx_depolarising = depolarizing_error(
        REFERENCE_CX_DEPOLARISING, 2
    )

    combined_cx = thermal_cx.compose(cx_depolarising)

    noise_model.add_all_qubit_quantum_error(
        thermal_u, ["u"]
    )

    noise_model.add_all_qubit_quantum_error(
        combined_cx, ["cx"]
    )

    return noise_model


# ==========================================================
# 5. FIDELITY SIMULATION
# ==========================================================

def calculate_fidelity(qc, noise_model):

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


# ==========================================================
# 6. ML FEATURE EXTRACTION
# ==========================================================

def extract_features(
    algorithm,
    num_qubits,
    complexity,
    qc
):

    gate_counts = qc.count_ops()

    row = {

        "num_qubits": num_qubits,

        "complexity": complexity,

        "circuit_depth": qc.depth(),

        "num_gates": qc.size(),

        "num_single_qubit_gates": gate_counts.get("u", 0),

        "num_cx_gates": gate_counts.get("cx", 0)
    }

    for name in ALGORITHMS:
        row[f"algorithm_{name}"] = int(
            algorithm == name
        )

    return row


# ==========================================================
# 7. GENERATE INDEPENDENT CIRCUITS
# ==========================================================

print("Generating independent circuit dataset...")

records = []

circuit_id = 0

for algorithm in ALGORITHMS:

    for num_qubits in NUM_QUBITS_LIST:

        for complexity in COMPLEXITY_LEVELS:

            for instance in range(CIRCUIT_INSTANCES):

                circuit_id += 1

                circuit_rng = np.random.default_rng(
                    SEED + circuit_id * 100
                )

                original = create_algorithm_circuit(
                    algorithm,
                    num_qubits,
                    complexity,
                    circuit_rng
                )

                qc = prepare_circuit(original)

                features = extract_features(
                    algorithm,
                    num_qubits,
                    complexity,
                    qc
                )

                records.append({

                    "circuit_id": circuit_id,

                    "algorithm": algorithm,

                    "num_qubits": num_qubits,

                    "complexity": complexity,

                    "circuit_depth": qc.depth(),

                    "num_gates": qc.size(),

                    "features": features,

                    "circuit": qc
                })

            print(
                f"Generated {algorithm}, "
                f"{num_qubits} qubits, "
                f"complexity {complexity}"
            )


# ==========================================================
# 8. REFERENCE FIDELITY
# ==========================================================

print("\nCalculating composite reference fidelities...")

reference_model = create_reference_model()

for record in records:

    record["reference_fidelity"] = calculate_fidelity(
        record["circuit"],
        reference_model
    )

print("Reference fidelity calculation complete.")


# ==========================================================
# 9. GROUP-BASED CALIBRATION / TEST SPLIT
# ==========================================================

data = pd.DataFrame([
    {
        "circuit_id": r["circuit_id"],
        "algorithm": r["algorithm"],
        "num_qubits": r["num_qubits"],
        "complexity": r["complexity"],
        "circuit_depth": r["circuit_depth"],
        "num_gates": r["num_gates"],
        "reference_fidelity": r["reference_fidelity"],
        **r["features"]
    }
    for r in records
])

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=SEED
)

train_indices, test_indices = next(
    splitter.split(
        data,
        groups=data["circuit_id"]
    )
)

train_data = data.iloc[train_indices].copy()
test_data = data.iloc[test_indices].copy()

train_ids = set(train_data["circuit_id"])
test_ids = set(test_data["circuit_id"])

assert train_ids.isdisjoint(test_ids)

print("\nCALIBRATION / TEST SPLIT")
print("------------------------")

print("Total circuits:", len(data))
print("Calibration circuits:", len(train_data))
print("Test circuits:", len(test_data))
print("Shared circuits:", len(train_ids.intersection(test_ids)))


# ==========================================================
# 10. CALIBRATE RB-INSPIRED DEPOLARISING MODEL
# ==========================================================

print("\nCalibrating RB-inspired depolarising model...")

train_records = [
    records[i] for i in train_indices
]


def rb_objective(p_cx):

    model = create_rb_model(p_cx)

    predictions = []

    for record in train_records:

        predictions.append(
            calculate_fidelity(
                record["circuit"], model
            )
        )

    predictions = np.asarray(predictions)

    actual = train_data["reference_fidelity"].to_numpy()

    return np.mean((predictions - actual) ** 2)


rb_fit = minimize_scalar(
    rb_objective,
    bounds=(0.00001, 0.05),
    method="bounded",
    options={"maxiter": 35}
)

best_rb_p = float(rb_fit.x)

print("Calibrated CX depolarising parameter:", best_rb_p)


# ==========================================================
# 11. CALIBRATE THERMAL MODEL
# ==========================================================

print("\nCalibrating thermal relaxation model...")


def thermal_objective(duration_scale):

    model = create_thermal_model(duration_scale)

    predictions = []

    for record in train_records:

        predictions.append(
            calculate_fidelity(
                record["circuit"], model
            )
        )

    predictions = np.asarray(predictions)

    actual = train_data["reference_fidelity"].to_numpy()

    return np.mean((predictions - actual) ** 2)


thermal_fit = minimize_scalar(
    thermal_objective,
    bounds=(0.1, 10.0),
    method="bounded",
    options={"maxiter": 35}
)

best_thermal_scale = float(thermal_fit.x)

print("Calibrated thermal duration scale:", best_thermal_scale)


# ==========================================================
# 12. TRAIN ML MODEL ON CALIBRATION CIRCUITS
# ==========================================================

print("\nTraining ML model on calibration circuits...")

feature_columns = [
    "num_qubits",
    "complexity",
    "circuit_depth",
    "num_gates",
    "num_single_qubit_gates",
    "num_cx_gates"
] + [
    f"algorithm_{name}" for name in ALGORITHMS
]

X_train = train_data[feature_columns]
y_train = train_data["reference_fidelity"]

ml_model = GradientBoostingRegressor(
    n_estimators=150,
    learning_rate=0.04,
    max_depth=3,
    random_state=SEED
)

ml_model.fit(X_train, y_train)

print("ML training complete.")


# ==========================================================
# 13. EVALUATE ONLY ON HELD-OUT CIRCUITS
# ==========================================================

print("\nEvaluating models on held-out circuits...")

rb_test_model = create_rb_model(best_rb_p)

thermal_test_model = create_thermal_model(
    best_thermal_scale
)

test_records = [
    records[i] for i in test_indices
]

rb_predictions = []
thermal_predictions = []

for record in test_records:

    rb_predictions.append(
        calculate_fidelity(
            record["circuit"],
            rb_test_model
        )
    )

    thermal_predictions.append(
        calculate_fidelity(
            record["circuit"],
            thermal_test_model
        )
    )

ml_predictions = ml_model.predict(
    test_data[feature_columns]
)

actual = test_data["reference_fidelity"].to_numpy()

predictions = {

    "RB-inspired Depolarising": np.asarray(rb_predictions),

    "Thermal Relaxation": np.asarray(thermal_predictions),

    "Machine Learning": np.asarray(ml_predictions)
}


# ==========================================================
# 14. CALCULATE METRICS
# ==========================================================

metric_records = []

for model_name, predicted in predictions.items():

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    metric_records.append({

        "model": model_name,

        "MAE": mae,

        "RMSE": rmse,

        "R2": r2
    })


metrics_df = pd.DataFrame(metric_records)

print("\nFINAL HELD-OUT MODEL COMPARISON")
print("--------------------------------")

print(metrics_df.to_string(index=False))


# ==========================================================
# 15. ALGORITHM-WISE METRICS
# ==========================================================

prediction_df = test_data[
    [
        "circuit_id",
        "algorithm",
        "num_qubits",
        "complexity",
        "reference_fidelity"
    ]
].copy()

prediction_df["rb_prediction"] = rb_predictions

prediction_df["thermal_prediction"] = thermal_predictions

prediction_df["ml_prediction"] = ml_predictions

prediction_df["rb_absolute_error"] = np.abs(
    prediction_df["rb_prediction"]
    - prediction_df["reference_fidelity"]
)

prediction_df["thermal_absolute_error"] = np.abs(
    prediction_df["thermal_prediction"]
    - prediction_df["reference_fidelity"]
)

prediction_df["ml_absolute_error"] = np.abs(
    prediction_df["ml_prediction"]
    - prediction_df["reference_fidelity"]
)

algorithm_metrics = (
    prediction_df.groupby("algorithm")
    .agg(
        RB_MAE=("rb_absolute_error", "mean"),
        Thermal_MAE=("thermal_absolute_error", "mean"),
        ML_MAE=("ml_absolute_error", "mean"),
        Test_Circuits=("circuit_id", "count")
    )
    .reset_index()
)

print("\nALGORITHM-WISE HELD-OUT RESULTS")
print("--------------------------------")

print(algorithm_metrics.to_string(index=False))


# ==========================================================
# 16. SAVE RESULTS
# ==========================================================

dataset_path = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_dataset_v2.csv"
)

metrics_path = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_metrics_v2.csv"
)

predictions_path = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_predictions_v2.csv"
)

algorithm_path = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_algorithm_metrics_v2.csv"
)

model_path = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_ml_model_v2.pkl"
)

calibration_path = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_calibration_parameters_v2.csv"
)

# Save circuit metadata and reference values.
data.drop(
    columns=["features"] if "features" in data.columns else [],
    errors="ignore"
).to_csv(dataset_path, index=False)

metrics_df.to_csv(metrics_path, index=False)

prediction_df.to_csv(predictions_path, index=False)

algorithm_metrics.to_csv(algorithm_path, index=False)

joblib.dump(ml_model, model_path)

pd.DataFrame([
    {
        "parameter": "RB_CX_depolarising",
        "calibrated_value": best_rb_p
    },
    {
        "parameter": "Thermal_duration_scale",
        "calibrated_value": best_thermal_scale
    },
    {
        "parameter": "Reference_CX_depolarising",
        "calibrated_value": REFERENCE_CX_DEPOLARISING
    }
]).to_csv(calibration_path, index=False)


# ==========================================================
# 17. MODEL MAE GRAPH
# ==========================================================

plt.figure(figsize=(9, 6))

plt.bar(
    metrics_df["model"],
    metrics_df["MAE"]
)

plt.xlabel("Model")

plt.ylabel("Mean Absolute Error")

plt.title("Fair Held-Out Noise Model Comparison")

plt.xticks(rotation=10)

plt.grid(axis="y")

plt.tight_layout()

mae_graph = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_mae_v2.png"
)

plt.savefig(mae_graph, dpi=300)

plt.show()


# ==========================================================
# 18. PREDICTED VS REFERENCE GRAPH
# ==========================================================

plt.figure(figsize=(9, 7))

for model_name, predicted in predictions.items():

    plt.scatter(
        actual,
        predicted,
        alpha=0.7,
        label=model_name
    )

minimum = min(
    actual.min(),
    *[p.min() for p in predictions.values()]
)

maximum = max(
    actual.max(),
    *[p.max() for p in predictions.values()]
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "k--",
    label="Perfect prediction"
)

plt.xlabel("Reference Fidelity")

plt.ylabel("Predicted Fidelity")

plt.title("Fair Held-Out Predicted vs Reference Fidelity")

plt.legend()

plt.grid(True)

plt.tight_layout()

prediction_graph = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_prediction_v2.png"
)

plt.savefig(prediction_graph, dpi=300)

plt.show()


# ==========================================================
# 19. FEATURE IMPORTANCE
# ==========================================================

importance_df = pd.DataFrame({

    "feature": feature_columns,

    "importance": ml_model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance_path = os.path.join(
    OUTPUT_DIR,
    "phase5_6_fair_feature_importance_v2.csv"
)

importance_df.to_csv(importance_path, index=False)


# ==========================================================
# 20. FINAL VERIFICATION
# ==========================================================

assert len(data) == (
    len(ALGORITHMS)
    * len(NUM_QUBITS_LIST)
    * len(COMPLEXITY_LEVELS)
    * CIRCUIT_INSTANCES
)

assert train_ids.isdisjoint(test_ids)

assert len(prediction_df) == len(test_indices)

assert np.isfinite(metrics_df[
    ["MAE", "RMSE", "R2"]
].to_numpy()).all()

assert prediction_df["reference_fidelity"].between(0, 1).all()

output_files = [
    dataset_path,
    metrics_path,
    predictions_path,
    algorithm_path,
    model_path,
    calibration_path,
    mae_graph,
    prediction_graph,
    importance_path
]

for path in output_files:
    assert os.path.exists(path)

print("\nFINAL VERIFICATION")
print("------------------")

print("Total circuits:", len(data))
print("Calibration circuits:", len(train_data))
print("Held-out test circuits:", len(test_data))
print("Shared circuit IDs:", len(train_ids.intersection(test_ids)))

print("\nGENERATED FILES")
print("----------------")

for path in output_files:
    print(path)

print("\nPHASE 5.6 FAIR VALIDATION V2 SUCCESSFUL")
