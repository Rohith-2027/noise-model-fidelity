# Quantum Computing Project — Master Results

Consolidated Phase 1–5.6 simulation results. These are Qiskit Aer simulation results, not physical quantum hardware measurements.

| Phase     | Experiment                       | Configuration / dataset                                                   | Primary results                                                                                                       | Additional results                                                                                           | Interpretation / limitation                                                         |
|:----------|:---------------------------------|:--------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|
| Phase 1   | Bell-state circuit               | 2 qubits; H(0), CX(0,1); 2 measurements                                   | Circuit verification successful                                                                                       | Prepared (|00> + |11>)/√2                                                                                    | Circuit construction check only.                                                    |
| Phase 2   | Ideal Aer simulation             | 1024 shots                                                                | 00: 534 (52.15%); 11: 490 (47.85%)                                                                                    | Only 00 and 11 observed                                                                                      | Finite-shot sampling.                                                               |
| Phase 3.1 | Depolarising noise               | H p=0.02; CX p=0.05; 1024 shots                                           | Ideal 00=521, 11=503; noisy 00=510, 11=489, 01=16, 10=9                                                               | Invalid outcomes=25/1024 (2.44%)                                                                             | Invalid outcomes are not full state infidelity.                                     |
| Phase 3.2 | Thermal relaxation               | T1=50 μs; T2=70 μs; H=100 ns; CX=500 ns; 1024 shots                       | Noisy 00=528, 11=490, 01=3, 10=3                                                                                      | Invalid outcomes=6/1024 (0.59%)                                                                              | T2≤2T1 satisfied; invalid outcomes are not full infidelity.                         |
| Phase 3.3 | Coherent over-rotation           | Target π/2; ε=0.10 rad (5.73°); actual=95.73°                             | Observed 00=45.12%; 11=54.88%                                                                                         | Theory 00=45.01%; 11=54.99%                                                                                  | Observed probabilities closely match theory.                                        |
| Phase 3.4 | ZZ interaction demonstration     | RZZ(φ=0.10); 1024 shots                                                   | Ideal 00=1024; noisy 00=1023, 11=1                                                                                    | Theory P(11)=0.25%; measured=0.10%                                                                           | Direct RZZ is not a full spectator-qubit crosstalk model.                           |
| Phase 3.5 | Noise drift                      | Depolarising p=1%,2%,3%,4%,5%; 4096 shots per point                       | Invalid outcomes: 0.61%, 1.03%, 1.51%, 2.20%, 2.39%                                                                   | Overall increase with simulated noise level                                                                  | Finite-shot rates need not be perfectly monotonic; not full infidelity.             |
| Phase 4.1 | Standard RB                      | Lengths 1,2,4,8,16,32,64; 10 samples; 1024 shots                          | α=0.9815±0.0015; EPC=0.0139±0.0011                                                                                    | EPG_CX=0.0092±0.0008; fit quality good; reduced χ²=0.107687                                                  | Latest verified run; confirm saved CSV before publication.                          |
| Phase 4.2 | Interleaved RB                   | CX interleaved; same lengths, samples and shots                           | α=0.9822±0.0006876; αc=0.9902±0.0005791; EPC=0.00735±0.0004343                                                        | Fit quality good; χ²=0.401993; systematic error=0.0193634; bounds=[0,0.0267133]                              | Report statistical and systematic uncertainty; EPC differs from Standard RB EPG_CX. |
| Phase 5.1 | RB-derived depolarising model    | CX depolarising p=0.0098 from interleaved EPC=0.00735                     | Bell-state density-matrix fidelity=0.992650; infidelity=0.007350                                                      | Matches expected fidelity 1−EPC=0.99265; 4096-shot counts 00=2009,11=2063,01=13,10=11                        | Only CX depolarising noise calibrated.                                              |
| Phase 5.2 | Thermal relaxation model         | T1=50 μs; T2=70 μs; H=100 ns; CX=500 ns                                   | Density-matrix fidelity=0.98728853; infidelity=0.01271147                                                             | 4096-shot counts 00=2025,11=2036,01=19,10=16; invalid=0.85%                                                  | Measurement invalid-outcome rate differs from state infidelity.                     |
| Phase 5.3 | ML noise model (corrected V2)    | Gradient Boosting; 1152 samples; 144 circuits; grouped split              | Train 920 samples/115 circuits; test 232 samples/29 circuits; zero circuit overlap                                    | MAE=0.004968; RMSE=0.006633; R²=0.991989                                                                     | Trained on depolarising-noise data; do not claim generalization to untrained noise. |
| Phase 5.4 | Algorithm fidelity prediction    | GHZ, QFT, Grover, QAOA, random; grouped split; 1440 samples; 180 circuits | MAE=0.010520; RMSE=0.016291; R²=0.991431                                                                              | Per-algorithm MAE: GHZ=0.005126; QFT=0.017117; Grover=0.017422; QAOA=0.008985; Random=0.005514               | Different dataset/evaluation from Phase 5.3; scores not directly comparable.        |
| Phase 5.5 | Model staleness under drift (V2) | 180 circuits; 900 simulations; drift multipliers 1.00–2.00                | At 1.00: stale MAE=0.012101, updated MAE=0.012101                                                                     | At 2.00: stale MAE=0.083176, RMSE=0.099737; updated MAE=0.008766, RMSE=0.012677                              | Results apply to this simulated drift setup.                                        |
| Phase 5.6 | Fair held-out comparison (V2)    | 150 circuits; calibration=112; test=38; zero shared IDs                   | RB: MAE=0.016798, RMSE=0.026530, R²=0.922852; Thermal: 0.010622, 0.018199, 0.963697; ML: 0.007555, 0.011325, 0.985941 | RB-inspired CX p=0.0252194; thermal duration scale=1.5985643. ML best overall; thermal wins QAOA and random. | Only 38 test circuits; QAOA has 4. Avoid overstating generalization.                |

## Phase 5.5 — Model staleness under drift

|   Drift multiplier |   Mean actual fidelity |   Stale MAE |   Stale RMSE |   Updated MAE |   Updated RMSE |
|-------------------:|-----------------------:|------------:|-------------:|--------------:|---------------:|
|               1    |               0.873398 |    0.012101 |     0.021774 |      0.012101 |       0.021774 |
|               1.25 |               0.848368 |    0.022011 |     0.029462 |      0.011459 |       0.01843  |
|               1.5  |               0.825201 |    0.042503 |     0.053311 |      0.009114 |       0.014456 |
|               1.75 |               0.803648 |    0.063127 |     0.077251 |      0.008271 |       0.012211 |
|               2    |               0.783507 |    0.083176 |     0.099737 |      0.008766 |       0.012677 |

## Phase 5.6 — Held-out model comparison

| Model                    |   Held-out MAE |   Held-out RMSE |   Held-out R² |
|:-------------------------|---------------:|----------------:|--------------:|
| RB-inspired depolarising |       0.016798 |        0.02653  |      0.922852 |
| Thermal relaxation       |       0.010622 |        0.018199 |      0.963697 |
| Machine Learning         |       0.007555 |        0.011325 |      0.985941 |

## Phase 5.6 — Algorithm-wise comparison

| Algorithm   |   RB-inspired MAE |   Thermal MAE |   ML MAE |   Test circuits |
|:------------|------------------:|--------------:|---------:|----------------:|
| GHZ         |          0.002766 |      0.002533 | 0.002415 |              10 |
| Grover      |          0.023629 |      0.011356 | 0.002477 |               8 |
| QAOA        |          0.011776 |      0.009793 | 0.012153 |               4 |
| QFT         |          0.032269 |      0.021324 | 0.01049  |               8 |
| Random      |          0.014546 |      0.009713 | 0.013825 |               8 |
