# P14 - Quantum Computing: Can Learned Noise Models Predict Algorithm Fidelity?

**Repository:** `noise-model-fidelity`
**Topic:** Randomised Benchmarking (RB) and noise modelling on a simulated quantum device.

A simulation-only study that builds a noisy quantum device with Qiskit Aer, characterises it
with Standard and Interleaved Randomised Benchmarking, and compares three fidelity-prediction
models: an **RB-derived depolarising model**, a **thermal-relaxation model**, and a
**Gradient Boosting machine-learning model**. The models are evaluated on five families of
quantum algorithms (GHZ, QFT, Grover, QAOA and random circuits).

> **Important:** every result in this repository comes from **Qiskit Aer simulation**, not from
> physical quantum hardware. Numbers are reproducible from the committed code and recorded
> outputs, but they are not hardware measurements.

---

## Table of contents

- [Problem statement](#problem-statement)
- [Project objectives](#project-objectives)
- [Technologies and libraries](#technologies-and-libraries)
- [Repository structure](#repository-structure)
- [Phase 1 - Bell-state circuit](#phase-1---bell-state-circuit)
- [Phase 2 - Ideal simulator](#phase-2---ideal-simulator)
- [Phase 3 - Noise models and experiments](#phase-3---noise-models-and-experiments)
- [Phase 4 - Randomised Benchmarking](#phase-4---randomised-benchmarking)
- [Phase 5 - Fidelity models and evaluation](#phase-5---fidelity-models-and-evaluation)
- [How the ML model is used](#how-the-ml-model-is-used)
- [Results and evaluation metrics](#results-and-evaluation-metrics)
- [Where results, datasets and plots are stored](#where-results-datasets-and-plots-are-stored)
- [Installation requirements](#installation-requirements)
- [Environment setup](#environment-setup)
- [Running each phase](#running-each-phase)
- [Experiment status: completed vs incomplete](#experiment-status-completed-vs-incomplete)
- [Limitations and future improvements](#limitations-and-future-improvements)
- [References](#references)

---

## Problem statement

Near-term quantum computers are noisy, and different noise processes (depolarising, thermal
relaxation, coherent over-rotation, crosstalk and slow drift) degrade different circuits in
different ways. Randomised Benchmarking gives compact gate-error estimates, but it is unclear how
well those RB-derived parameters predict the fidelity of larger, structured quantum algorithms.
This project asks:

> **How well do RB-derived noise models predict algorithm fidelity, and can a learned
> (machine-learning) correction improve those predictions?**

The study answers this inside a controlled simulator: the "ground truth" fidelity of a circuit is
computed exactly from a density-matrix simulation, and each model is scored against it on
held-out circuits.

---

## Project objectives

1. Build a simulated quantum device with Qiskit Aer and inject several noise types.
2. Characterise the device with **Standard RB** and **Interleaved RB**, extracting error-per-Clifford (EPC).
3. Build three fidelity models:
   - Model 1 - depolarising noise model calibrated from RB.
   - Model 2 - thermal-relaxation (T1/T2) model.
   - Model 3 - machine-learning model (Gradient Boosting via scikit-learn).
4. Predict the fidelity of five algorithm families: GHZ, QFT, Grover, QAOA and random circuits.
5. Evaluate with held-out circuits and measure how model accuracy decays under noise drift.

---

## Technologies and libraries

| Technology | Purpose | Version used |
|:--|:--|:--|
| Python | Programming language | 3.14.7 |
| [Qiskit](https://qiskit.org/) | Quantum circuits and transpilation | 2.6.3 |
| [Qiskit Aer](https://qiskit.github.io/qiskit-aer/) | Ideal and noisy quantum simulation | 0.18.4 |
| [Qiskit Experiments](https://qiskit-community.github.io/qiskit-experiments/) | StandardRB / InterleavedRB | 0.14.2 |
| [scikit-learn](https://scikit-learn.org/) | Gradient Boosting regression, splits and metrics | 1.10.0 |
| NumPy | Numerical arrays and RNG | 2.5.5 |
| pandas | Datasets and result tables | 3.1.2 |
| Matplotlib | Plots | 3.11.2 |
| SciPy | Bounded scalar optimisation for model calibration | 1.18.1 |
| joblib | Saving/loading trained models (`.pkl`) | 1.6.0 |

Exact versions are pinned in [`requirements.txt`](requirements.txt).

---

## Repository structure

```
noise-model-fidelity/
├── README.md
├── requirements.txt
├── .gitignore
├── P14.docx                      # Original project brief
├── phase1/
│   └── phase1_test.py
├── phase2/
│   └── phase2_test.py
├── phase3/
│   ├── phase3_1_depolarising.py
│   ├── phase3_2_thermal_relaxation.py
│   ├── phase3_3_coherent_overrotation.py
│   ├── phase3_4_zz_crosstalk.py
│   └── phase3_5_noise_drift.py
├── phase4/
│   ├── phase4_standard_rb.py
│   └── phase4_interleaved_rb.py
├── phase5/
│   ├── phase5_1_rb_depolarising.py
│   ├── phase5_2_thermal_relaxation.py
│   ├── phase5_3_ml_noise_model_v2.py
│   ├── phase5_4_algorithm_fidelity.py
│   ├── phase5_5_noise_drift_analysis_v2.py
│   └── phase5_6_fair_validation_v2.py
├── literature_review/
│   ├── Paper_1_Magesan_2011.pdf
│   ├── Paper_2_Emerson_2005.pdf
│   ├── Paper_3_Knill_2008.pdf
│   ├── Paper_4_Qiskit_Experiments_2023.pdf
│   └── Paper_5_Proctor_2022.pdf
└── output/                       # Archived experimental outputs
    ├── QC_Master_Results.md      # Human-readable consolidated results
    ├── QC_Master_Results.csv
    ├── QC_Master_Results.xlsx
    ├── phase3/
    │   └── phase3_5_noise_drift.png
    ├── phase4/
    │   ├── standard_rb_results.csv
    │   ├── standard_rb_decay.png
    │   ├── interleaved_rb_results.csv
    │   └── interleaved_rb_decay.png
    └── phase5/
        ├── phase5_1/rb_depolarising_model_results.csv
        ├── phase5_2/thermal_relaxation_model_results.csv
        ├── phase5_3/  (dataset, predictions, feature importance, model.pkl, plot)
        ├── phase5_4/  (dataset, predictions, per-algorithm metrics, model.pkl, plots)
        ├── phase5_5/  (drift dataset, staleness metrics, plots)
        └── phase5_6/  (fair dataset, predictions, metrics, calibration, model.pkl, plots)
```

The phase folders are kept exactly as originally organised. Nothing was moved or renamed.

---

## Phase 1 - Bell-state circuit

**File:** `phase1/phase1_test.py` (completed)

Builds a 2-qubit, 2-classical-bit Bell-state circuit with `H(0)` and `CX(0,1)`, then measures both
qubits. The script verifies the circuit structure with assertions: 2 qubits, 2 classical bits,
one `h`, one `cx` and two `measure` operations. This is a construction check only - no simulation
is run in Phase 1.

---

## Phase 2 - Ideal simulator

**File:** `phase2/phase2_test.py` (completed)

Transpiles the Bell circuit for `AerSimulator`, runs it with **1024 shots**, and prints the
measurement counts and probabilities. Assertions confirm exactly 1024 shots and that only `00`
and `11` are observed.

Recorded result: `00 = 534 (52.15%)`, `11 = 490 (47.85%)`. The deviation from 50/50 is ordinary
finite-shot sampling noise.

---

## Phase 3 - Noise models and experiments

Phase 3 deliberately isolates different physical noise mechanisms on the same Bell-state
benchmark. All runs use `seed_simulator=42` for reproducibility.

| Script | Noise type | Key configuration | Recorded outcome |
|:--|:--|:--|:--|
| `phase3_1_depolarising.py` | Depolarising | H `p=0.02`; CX `p=0.05`; 1024 shots | Invalid outcomes `25/1024 = 2.44%` |
| `phase3_2_thermal_relaxation.py` | Thermal relaxation | T1=50 us, T2=70 us, H=100 ns, CX=500 ns; 1024 shots | Invalid outcomes `6/1024 = 0.59%` |
| `phase3_3_coherent_overrotation.py` | Coherent over-rotation | Target pi/2, extra epsilon=0.10 rad (5.73 deg) | Observed 00=45.12%, 11=54.88% (theory 45.01% / 54.99%) |
| `phase3_4_zz_crosstalk.py` | ZZ interaction | Direct `RZZ(phi=0.10)` inserted | Ideal 00=1024; noisy 00=1023, 11=1 (theory P(11)=0.25%) |
| `phase3_5_noise_drift.py` | Slow noise drift | Depolarising 1%-5%, 4096 shots per point | Invalid: 0.61%, 1.03%, 1.51%, 2.20%, 2.39% |

### What each experiment demonstrates

- **3.1 Depolarising noise** - the standard "worst-case" Pauli noise model. It produces invalid
  Bell outcomes (`01`, `10`) and is the noise used to train the machine-learning models later.
- **3.2 Thermal relaxation** - an amplitude-damping + dephasing model parameterised by T1/T2 and
  gate duration. It is physically motivated and produces a small invalid-outcome rate.
- **3.3 Coherent over-rotation** - a *unitary* error (an extra `RY(epsilon)`) rather than a
  stochastic channel. The measured probabilities closely follow the analytic prediction, showing
  that coherent errors bias outcomes instead of merely adding noise.
- **3.4 ZZ crosstalk** - a direct `RZZ(phi)` interaction is inserted between the two qubits. This
  is a **demonstration** of the ZZ effect, not a full spectator-qubit crosstalk model (see
  limitations).
- **3.5 Noise drift** - depolarising strength is increased over five simulated time points to
  show how error rates grow over time. The saved plot is
  `output/phase3/phase3_5_noise_drift.png`.

> In Phases 3.1, 3.2 and 3.5 the reported "invalid outcome percentage" is the fraction of
> non-Bell measurement outcomes. It is a measurement-level proxy, **not** full state infidelity.

---

## Phase 4 - Randomised Benchmarking

Both scripts use `qiskit_experiments.library`, qubits `(0, 1)`, sequence lengths
`[1, 2, 4, 8, 16, 32, 64]`, `num_samples=10`, `1024` shots and `seed=42`. The simulator noise model
uses depolarising errors on `sx`/`x` (`0.001`) and `cx` (`0.01`).

### Standard RB (`phase4_standard_rb.py`)

Random Clifford sequences of increasing length are applied to the qubits and then inverted. The
survival probability decays exponentially; fitting the decay gives the error per Clifford (EPC).
This measures the *average* error of the Clifford gate set.

Recorded fit:

- alpha = `0.9815 +/- 0.0015`
- EPC = `0.0139 +/- 0.0011`
- EPG_CX = `0.0092 +/- 0.0008`
- Reduced chi-squared = `0.107687` (good fit)

Artifacts: `output/phase4/standard_rb_results.csv`, `output/phase4/standard_rb_decay.png`.

### Interleaved RB (`phase4_interleaved_rb.py`)

Interleaved RB inserts a **specific target gate** (here `CXGate`) between random Cliffords. From
the reference and interleaved decay rates it isolates the error of that gate. This is the estimate
used to calibrate the RB-derived depolarising model in Phase 5.

Recorded fit (target = CX):

- alpha = `0.9822 +/- 0.0007`
- alpha_c = `0.9902 +/- 0.0006`
- EPC = `0.0073 +/- 0.0004`
- chi-squared = `0.401993`
- EPC systematic error = `0.0193634`, bounds `[0, 0.0267133]`

Artifacts: `output/phase4/interleaved_rb_results.csv`, `output/phase4/interleaved_rb_decay.png`.

> Standard RB reports **EPG_CX (0.0092)** while Interleaved RB reports a **CX EPC (0.00735)**.
> These are different quantities (average error-per-gate vs. a gate-specific interleaved
> estimate) and should not be compared directly. The Interleaved EPC is the calibration input for
> Phase 5.1.

---

## Phase 5 - Fidelity models and evaluation

### 5.1 RB-derived depolarising model - `phase5_1_rb_depolarising.py`

Converts the Interleaved-RB CX error into a depolarising parameter. For dimension `d = 2^2 = 4`:

```
EPC = p * (d - 1) / d      =>      p = EPC * d / (d - 1)
```

With `CX_EPC = 0.00735`, the calibrated parameter is `p = 0.0098`. The script then simulates the
Bell state under that depolarising model and computes the exact density-matrix fidelity.

- State fidelity = `0.992650`
- State infidelity = `0.007350` (equals `1 - EPC`, as expected)
- 4096-shot counts: `00=2009`, `11=2063`, `01=13`, `10=11`

Artifact: `output/phase5/phase5_1/rb_depolarising_model_results.csv`.

### 5.2 Thermal-relaxation model - `phase5_2_thermal_relaxation.py`

Builds a `thermal_relaxation_error` model from `T1=50 us`, `T2=70 us`, `H=100 ns`, `CX=500 ns`,
simulates the Bell state with a density matrix and measures fidelity.

- State fidelity = `0.98728853`
- State infidelity = `0.01271147`
- 4096-shot counts: `00=2025`, `11=2036`, `01=19`, `10=16` (invalid = 0.85%)

Artifact: `output/phase5/phase5_2/thermal_relaxation_model_results.csv`.

### 5.3 Machine-learning noise model (V2) - `phase5_3_ml_noise_model_v2.py`

Generates a synthetic dataset of random circuits (types `ghz`, `random`, `rotation`; 2-3 qubits;
1-4 layers; 6 independent instances each) and evaluates the **exact** fidelity of each circuit
under 8 random depolarising configurations. This yields **1152 samples across 144 circuits**.

Features: qubit count, layers, depth, total gates, single-qubit gate count, CX count,
single-qubit noise, CX noise, and one-hot circuit type. The target is the exact fidelity.

A **grouped** `GroupShuffleSplit` (80/20, grouped by `circuit_id`) guarantees that no circuit
appears in both train and test sets: **920 train samples / 115 circuits** and
**232 test samples / 29 circuits**, zero overlap.

Model: `GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42)`.

Recorded metrics: **MAE = 0.004968, RMSE = 0.006633, R^2 = 0.991989**.

Artifacts (5 files): dataset, predictions, feature importance, trained model `.pkl`, and a
predicted-vs-actual plot, under `output/phase5/phase5_3/`.

### 5.4 Algorithm-level fidelity prediction - `phase5_4_algorithm_fidelity.py`

Extends the ML approach to **five algorithm families** (`ghz`, `qft`, `grover`, `qaoa`, `random`),
2-3 qubits and complexity levels 1-3, with 6 instances and 8 noise settings:
**1440 samples across 180 circuits**. Circuits are transpiled to the `u`/`cx` basis before
simulation.

Using the same grouped split and Gradient Boosting setup:

- Overall: **MAE = 0.010520, RMSE = 0.016291, R^2 = 0.991431**
- Per-algorithm MAE: GHZ `0.005126`, QFT `0.017117`, Grover `0.017422`, QAOA `0.008985`,
  Random `0.005514`

Artifacts (7 files) under `output/phase5/phase5_4/`, including the trained model used by Phase 5.5.

> Phase 5.3 and Phase 5.4 use different datasets and targets, so their scores are **not directly
> comparable**.

### 5.5 Model staleness under noise drift (V2) - `phase5_5_noise_drift_analysis_v2.py`

Loads the trained Phase 5.4 model and studies what happens when the device drifts. Fresh circuits
are simulated at five drift multipliers (`1.0, 1.25, 1.5, 1.75, 2.0`) of the baseline noise, and
each circuit is scored two ways:

- **stale prediction** - the model's prediction using the *old* calibration;
- **updated prediction** - the model re-evaluated with the *current* noise values.

Dataset: **180 circuits x 5 drift levels = 900 simulations**.

Recorded staleness summary:

| Drift | Mean actual fidelity | Stale MAE | Stale RMSE | Updated MAE | Updated RMSE |
|--:|--:|--:|--:|--:|--:|
| 1.00 | 0.873398 | 0.012101 | 0.021774 | 0.012101 | 0.021774 |
| 1.25 | 0.848368 | 0.022011 | 0.029462 | 0.011459 | 0.018430 |
| 1.50 | 0.825201 | 0.042503 | 0.053311 | 0.009114 | 0.014456 |
| 1.75 | 0.803648 | 0.063127 | 0.077251 | 0.008271 | 0.012211 |
| 2.00 | 0.783507 | 0.083176 | 0.099737 | 0.008766 | 0.012677 |

The stale-model error grows roughly one order of magnitude by 2x drift, while re-calibration keeps
the error low. Artifacts (5 files) under `output/phase5/phase5_5/`.

### 5.6 Fair held-out comparison (V2) - `phase5_6_fair_validation_v2.py`

The most rigorous comparison. It defines a **composite reference device** (thermal relaxation plus
a CX depolarising term) to generate the ground-truth fidelity, then evaluates all three models on
the *same* held-out circuits:

1. **RB-inspired depolarising model** - one free CX depolarising parameter, fitted by bounded
   scalar optimisation (`scipy.optimize.minimize_scalar`).
2. **Thermal-relaxation model** - one free gate-duration scale, fitted the same way.
3. **Gradient Boosting model** - trained on the calibration circuits only.

Setup: 5 algorithms x 2-3 qubits x complexity 1-3 x 5 instances = **150 circuits**;
**112 calibration / 38 held-out**, zero shared circuit IDs. The ML model is trained only on the
calibration split and scored on the held-out split.

Held-out metrics:

| Model | MAE | RMSE | R^2 |
|:--|--:|--:|--:|
| RB-inspired depolarising | 0.016798 | 0.026530 | 0.922852 |
| Thermal relaxation | 0.010622 | 0.018199 | 0.963697 |
| **Machine Learning** | **0.007555** | **0.011325** | **0.985941** |

Calibrated parameters: RB CX depolarising `p = 0.0252194`, thermal duration scale `1.5985643`.

Per-algorithm held-out MAE (lower is better):

| Algorithm | Test circuits | RB | Thermal | ML |
|:--|--:|--:|--:|--:|
| GHZ | 10 | 0.002766 | 0.002533 | 0.002415 |
| Grover | 8 | 0.023629 | 0.011356 | 0.002477 |
| QAOA | 4 | 0.011776 | 0.009793 | 0.012153 |
| QFT | 8 | 0.032269 | 0.021324 | 0.010490 |
| Random | 8 | 0.014546 | 0.009713 | 0.013825 |

The ML model is best overall; the thermal model is best for QAOA and random circuits. Artifacts
(9 files) under `output/phase5/phase5_6/`.

---

## How the ML model is used

Machine learning is implemented with **scikit-learn** (`sklearn.ensemble.GradientBoostingRegressor`).
The model performs **supervised regression**: it learns a mapping from cheap, circuit-level
features to the exact simulated fidelity.

- **Inputs (features):** number of qubits, complexity/layers, circuit depth, total gates,
  single-qubit gate count, CX gate count, one-hot algorithm/circuit type (and noise parameters in
  Phases 5.3-5.5).
- **Target:** exact state fidelity from a density-matrix Aer simulation.
- **Leakage control:** `GroupShuffleSplit` groups by `circuit_id`, so all noise settings of one
  circuit stay on the same side of the split.
- **Evaluation:** MAE, RMSE and R^2 on the unseen test circuits.
- **Persistence:** trained models are saved with `joblib` as `.pkl` files and reloaded in Phase 5.5.

The point of the ML model is to act as a **learned correction** on top of physics-inspired models:
it can capture feature interactions (e.g. depth x CX count) that a single-parameter depolarising
or thermal model cannot.

---

## Results and evaluation metrics

Three regression metrics are used consistently:

- **MAE** (Mean Absolute Error) = mean of `|actual - predicted|`. Same units as fidelity;
  easy to interpret as an average absolute fidelity error.
- **RMSE** (Root Mean Squared Error) = `sqrt(mean((actual - predicted)^2))`. Penalises large
  errors more strongly than MAE.
- **R^2** (coefficient of determination) = `1 - SS_res / SS_tot`. Fraction of variance explained;
  `1.0` is perfect, `0.0` is no better than predicting the mean.

### Consolidated headline results (from `output/QC_Master_Results.md`)

| Phase | Experiment | Primary recorded result |
|:--|:--|:--|
| 1 | Bell-state circuit | Structure verified |
| 2 | Ideal simulation | 00=52.15%, 11=47.85% (1024 shots) |
| 3.1 | Depolarising | 2.44% invalid outcomes |
| 3.2 | Thermal relaxation | 0.59% invalid outcomes |
| 3.3 | Coherent over-rotation | 00=45.12%, 11=54.88% (matches theory) |
| 3.4 | ZZ demonstration | 00=1023, 11=1 (theory P(11)=0.25%) |
| 3.5 | Noise drift | Invalid 0.61% -> 2.39% |
| 4.1 | Standard RB | EPC=0.0139 +/- 0.0011 |
| 4.2 | Interleaved RB | CX EPC=0.0073 +/- 0.0004 |
| 5.1 | RB depolarising model | Fidelity=0.992650 |
| 5.2 | Thermal model | Fidelity=0.987289 |
| 5.3 | ML noise model | MAE=0.004968, RMSE=0.006633, R^2=0.991989 |
| 5.4 | Algorithm prediction | MAE=0.010520, RMSE=0.016291, R^2=0.991431 |
| 5.5 | Staleness under drift | Stale MAE 0.0121 -> 0.0832 at 2x drift |
| 5.6 | Fair held-out comparison | ML MAE=0.007555 (best), R^2=0.985941 |

---

## Where results, datasets and plots are stored

All archived, committed outputs live under **`output/`**:

- **Master summary:** `output/QC_Master_Results.md` (recommended, human-readable),
  plus `QC_Master_Results.csv` and `QC_Master_Results.xlsx` machine-readable exports.
- **Datasets (CSV):** `output/phase5/phase5_*/` - ML training/test sets and reference-fidelity data.
- **Predictions and metrics (CSV):** per-phase, per-algorithm predictions, errors, staleness
  and calibration parameters.
- **Plots (PNG):** RB decay curves, noise-drift plot, predicted-vs-actual scatter plots,
  feature-importance comparisons and model-staleness plots.
- **Trained models (`.pkl`):** Phase 5.3, 5.4 and 5.6 Gradient Boosting models, reloadable with
  `joblib.load(...)`.

**Note on regeneration:** each phase script writes its artifacts *next to the script*
(e.g. `phase5/`), using `Path(__file__).parent` / `os.path.dirname(__file__)`. The copies under
`output/` are the curated, committed results. Re-running a script regenerates `.csv`, `.png` and
`.pkl` files locally without overwriting the archived copies.

Phase 1 and Phase 2 do not write separate artifact files; their results are recorded in the master
summary (`output/phase1` and `output/phase2` are empty placeholders).

---

## Installation requirements

- **Python 3.10+** (validated on Python 3.14.7 on Windows).
- The pinned packages in `requirements.txt` (Qiskit, Qiskit Aer, Qiskit Experiments, scikit-learn,
  SciPy, pandas, NumPy, Matplotlib, joblib).
- A working C/C++ runtime is *not* required for the pinned wheels on Windows/macOS/Linux.

Optional for headless servers: set a non-interactive Matplotlib backend (`Agg`) so the
`plt.show()` calls do not block.

---

## Environment setup

```bash
# 1. Clone
git clone https://github.com/Rohith-2027/noise-model-fidelity.git
cd noise-model-fidelity

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (cmd)
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Headless / no-display environments:

```powershell
# PowerShell
$env:MPLBACKEND = "Agg"
```

```bash
# bash
export MPLBACKEND=Agg
```

---

## Running each phase

Run every command from the repository root. Each script uses in-script `assert` checks and prints
`... VERIFICATION SUCCESSFUL` when it passes.

```bash
# Phase 1
python phase1/phase1_test.py

# Phase 2
python phase2/phase2_test.py

# Phase 3 (each experiment is independent)
python phase3/phase3_1_depolarising.py
python phase3/phase3_2_thermal_relaxation.py
python phase3/phase3_3_coherent_overrotation.py
python phase3/phase3_4_zz_crosstalk.py
python phase3/phase3_5_noise_drift.py

# Phase 4 (RB can be slow; each run executes many circuits)
python phase4/phase4_standard_rb.py
python phase4/phase4_interleaved_rb.py

# Phase 5
python phase5/phase5_1_rb_depolarising.py
python phase5/phase5_2_thermal_relaxation.py
python phase5/phase5_3_ml_noise_model_v2.py
python phase5/phase5_4_algorithm_fidelity.py
python phase5/phase5_5_noise_drift_analysis_v2.py   # requires Phase 5.4 model (see note)
python phase5/phase5_6_fair_validation_v2.py
```

**Execution-order dependency:** `phase5_5_noise_drift_analysis_v2.py` loads
`phase5/phase5_4_algorithm_model.pkl`, which is created by `phase5_4_algorithm_fidelity.py`.
Run Phase 5.4 first, or copy the committed model from
`output/phase5/phase5_4/phase5_4_algorithm_model.pkl` into `phase5/` before running Phase 5.5.

Phases 5.1, 5.2, 5.3, 5.4 and 5.6 are self-contained. Phase 5.1 uses the Phase 4.2 CX EPC as a
hard-coded input (`CX_EPC = 0.00735`), so it does not need to be run after Phase 4.

---

## Experiment status: completed vs incomplete

**Completed (implemented in code and recorded outputs committed):**

- Phase 1: Bell-state circuit construction and verification.
- Phase 2: Ideal 1024-shot Aer simulation.
- Phase 3.1-3.5: five noise experiments, all with terminal output captured in the master results.
- Phase 4.1-4.2: Standard RB and Interleaved RB with saved CSV and decay plots.
- Phase 5.1-5.2: RB-derived depolarising and thermal-relaxation fidelity models.
- Phase 5.3-5.4: Gradient Boosting models with grouped train/test splits and recorded metrics.
- Phase 5.5: model-staleness analysis under synthetic noise drift.
- Phase 5.6: fair held-out comparison of all three models.

**Known gaps / caveats (not silent failures):**

- All experiments are **simulations**; there is no hardware execution.
- Phase 1 and Phase 2 have no dedicated artifact files (only master-summary entries).
- Phase 3.4 is a direct `RZZ` demonstration, **not** a full spectator-qubit crosstalk model.
- Phase 5.5 drift is a **synthetic scaling** of depolarising parameters, not measured temporal drift.
- Phase 5.6 has a small held-out set (38 circuits; QAOA only 4), so per-algorithm numbers are noisy.
- Phases 5.3 and 5.4 use different datasets/targets; their metrics are not directly comparable.
- Standard RB `EPG_CX` and Interleaved RB `EPC` measure different things and are reported separately.

---

## Limitations and future improvements

**Limitations**

- Simulator-only study; noise is idealised and parameterised, not measured on hardware.
- Only 2-3 qubits and shallow circuits - no scaling study.
- Depolarising noise dominates the ML training data (Phases 5.3-5.5); generalisation to untrained
  noise channels is not demonstrated.
- Drift is modelled as a multiplicative scaling of static parameters, not a time series.
- Small held-out evaluation in Phase 5.6; QAOA has only 4 test circuits.
- Reported Phase 3 "invalid outcome" percentages are measurement proxies, not state infidelity.
- No cross-validation, confidence intervals or uncertainty estimates for the ML models.

**Future improvements**

- Run the same pipeline on real IBM/Qiskit backends and compare with simulator predictions.
- Extend to more qubits, deeper circuits and more algorithm families.
- Include coherent, crosstalk and drift features directly in the ML model.
- Model drift as a temporal process and study retraining schedules.
- Replace Gradient Boosting with uncertainty-aware models (e.g. Gaussian processes, quantile
  boosting) and add proper cross-validation.
- Perform a full spectator-qubit crosstalk experiment and a randomised-benchmarking-based noise
  spectroscopy workflow.
- Increase the held-out test size and report bootstrap confidence intervals.

---

## References

The `literature_review/` folder contains the core papers used for this project:

1. **E. Magesan, J. M. Gambetta, J. Emerson (2011).** *Scalable and Robust Randomized
   Benchmarking of Quantum Processes.* Phys. Rev. Lett. - `Paper_1_Magesan_2011.pdf`.
2. **J. Emerson, R. Alicki, K. Zyczkowski (2005).** *Scalable Noise Estimation with Random Unitary
   Operators.* J. Opt. B - `Paper_2_Emerson_2005.pdf`.
3. **E. Knill et al. (2008).** *Randomized Benchmarking of Quantum Gates.* Phys. Rev. A -
   `Paper_3_Knill_2008.pdf`.
4. **Qiskit Experiments (2023).** *Qiskit Experiments: A Python package to characterize and
   calibrate quantum computers.* - `Paper_4_Qiskit_Experiments_2023.pdf`.
5. **T. Proctor et al. (2022).** *Randomized benchmarking with mirror circuits / system-level
   benchmarking.* - `Paper_5_Proctor_2022.pdf`.

The original project brief and learning plan are in [`P14.docx`](P14.docx).

---

*Built with Qiskit, Qiskit Aer, Qiskit Experiments and scikit-learn. All results are simulation
outputs and are reproducible from the committed scripts and pinned dependencies.*
