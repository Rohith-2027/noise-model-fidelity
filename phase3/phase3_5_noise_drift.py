
import matplotlib.pyplot as plt
from pathlib import Path

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# ---------------------------------------
# STEP 1: EXPERIMENT PARAMETERS
# ---------------------------------------

SHOTS = 4096

# Noise increases over five simulated time points
noise_levels = [0.01, 0.02, 0.03, 0.04, 0.05]

time_points = [1, 2, 3, 4, 5]

# ---------------------------------------
# STEP 2: CREATE BELL STATE CIRCUIT
# ---------------------------------------

qc = QuantumCircuit(2, 2)

qc.h(0)
qc.cx(0, 1)

qc.measure([0, 1], [0, 1])

# ---------------------------------------
# STEP 3: SIMULATE NOISE DRIFT
# ---------------------------------------

invalid_percentages = []

print("PHASE 3.5 - QUANTUM DEVICE NOISE DRIFT")
print("--------------------------------------")

print("\nCircuit:")
print(qc.draw())

for index, noise_level in enumerate(noise_levels):

    # Create a new noise model for each time point
    noise_model = NoiseModel()

    # Apply increasing depolarising noise
    h_error = depolarizing_error(noise_level, 1)
    cx_error = depolarizing_error(noise_level, 2)

    noise_model.add_all_qubit_quantum_error(
        h_error, ["h"]
    )

    noise_model.add_all_qubit_quantum_error(
        cx_error, ["cx"]
    )

    # Create noisy simulator
    simulator = AerSimulator(noise_model=noise_model)

    # Compile and execute circuit
    compiled_circuit = transpile(
        qc,
        simulator
    )

    result = simulator.run(
        compiled_circuit,
        shots=SHOTS,
        seed_simulator=42 + index
    ).result()

    counts = result.get_counts()

    # Calculate invalid Bell-state outcomes
    invalid = (
        counts.get("01", 0) +
        counts.get("10", 0)
    )

    invalid_percentage = (invalid / SHOTS) * 100

    invalid_percentages.append(invalid_percentage)

    # Display results
    print(f"\nTime Point: {time_points[index]}")
    print(f"Depolarising Noise: {noise_level * 100:.1f}%")
    print("Measurement Counts:", counts)
    print(f"Invalid Outcomes: {invalid}")
    print(f"Invalid Percentage: {invalid_percentage:.2f}%")

# ---------------------------------------
# STEP 4: DISPLAY DRIFT SUMMARY
# ---------------------------------------

print("\nNOISE DRIFT SUMMARY")
print("-------------------")

for time, noise, error in zip(
    time_points,
    noise_levels,
    invalid_percentages
):
    print(
        f"Time {time}: Noise = {noise * 100:.1f}%, "
        f"Invalid Outcomes = {error:.2f}%"
    )

# ---------------------------------------
# STEP 5: PLOT NOISE DRIFT
# ---------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    time_points,
    invalid_percentages,
    marker="o",
    linewidth=2
)

plt.title("Quantum Device Noise Drift")
plt.xlabel("Time Point")
plt.ylabel("Invalid Bell-State Outcomes (%)")

plt.xticks(time_points)
plt.grid(True)

plt.tight_layout()

# Save plot inside the phase3 folder
plot_path = (
    Path(__file__).resolve().parent /
    "phase3_5_noise_drift.png"
)

plt.savefig(plot_path, dpi=300)

print("\nGraph saved at:")
print(plot_path)

plt.show()

# ---------------------------------------
# STEP 6: VERIFICATION
# ---------------------------------------

assert len(invalid_percentages) == 5
assert all(0 <= value <= 100 for value in invalid_percentages)

print("\nPHASE 3.5 VERIFICATION SUCCESSFUL")
