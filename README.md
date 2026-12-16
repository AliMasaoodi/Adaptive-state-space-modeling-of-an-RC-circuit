# Adaptive state-space modeling of an RC circuit

How accurately can we predict capacitor voltage over 3.84 seconds when the gate voltage changes the charging rate? This experiment compares five ways to estimate that rate using the same simulated RC circuit.

**Nonlinear least squares (NLS) achieved the lowest overall rollout RMSE at 1.80 mV.** Recursive least squares (RLS) came second at 3.11 mV and performed best on step inputs. The compact Mamba model reduced rollout RMSE by 92.76% relative to the fixed model.

[Classical models](01_Classical_RC.ipynb) · [Mamba and model comparison](02_Mamba_RC.ipynb) · [Test metrics](results/all_metrics.csv) · [Figure gallery](Figures Results/)

## Test results

![Five models compared on voltage prediction and charging coefficient errors](Figures Results/Five_model_metrics.png)

*Figure 1. Lower values indicate smaller errors. The logarithmic scales keep the fixed model and the more accurate models visible together.*

| Model | One-step RMSE (mV) | Rollout RMSE (mV) | Rollout MAE (mV) |
|:---|---:|---:|---:|
| NLS | **9.15** | **1.80** | **0.98** |
| RLS | 9.22 | 3.11 | 1.85 |
| NLMS | 9.46 | 26.71 | 10.24 |
| Mamba | 10.13 | 39.38 | 22.79 |
| Fixed | 122.41 | 544.04 | 361.86 |

The table pools 12,288 transitions from 32 held-out sequences. All errors use the clean simulated voltage as the reference. Root mean square error (RMSE) gives greater weight to large misses. Mean absolute error (MAE) measures the average size of a miss.

- **One-step prediction** starts each step from the measured capacitor voltage. NLMS and RLS predict first, then update their weights using the new observation.
- **Rollout** starts with one measured voltage and feeds each prediction into the next step. All models receive the recorded input and gate signals. NLMS and RLS keep their trained weights fixed throughout the rollout.

Why can rollout error be smaller? Each one-step prediction inherits measurement noise. A rollout introduces that noise only at initialization. When the charging model fits well, the effect of the initial error can decay. A poorly estimated charging rate can instead cause errors to persist.

## Voltage response on a mixed input

![Sequence 227 showing input and gate voltages, charging coefficient, capacitor voltage and signed error](Figures Results/RC_response.png)

*Figure 2. Read the panels from top to bottom. The gate changes the charging rate, which determines how quickly the capacitor follows the input. The bottom panel separates errors that are hard to see in the overlapping voltage traces.*

Sequence 227 is the first mixed test sequence by ID. At startup the fixed model charges too quickly. The gate-dependent models follow the slower initial response more closely. The results below show whether that advantage carries over to other inputs.

## Performance by waveform

![One-step and rollout errors for steps, ramps, multisine and mixed signals](Figures Results/Test_waveforms.png)

*Figure 3. The best model depends on the input. RLS leads on steps, while NLS leads on the other three waveform families.*

| Rollout RMSE (mV) | Steps | Ramps | Multisine | Mixed |
|:---|---:|---:|---:|---:|
| NLS | 1.57 | **1.47** | **2.00** | **2.08** |
| RLS | **1.10** | 4.58 | 3.38 | 2.23 |
| NLMS | 30.95 | 11.26 | 20.72 | 36.59 |
| Mamba | 35.62 | 45.06 | 36.64 | 39.50 |
| Fixed | 654.24 | 442.06 | 473.82 | 579.63 |

The one-step errors for RLS and NLMS differ by only 0.24 mV overall. Over a full rollout, NLMS has about 8.6 times the RMSE of RLS. The rollout test reveals how well the learned charging curve works without further voltage measurements.

## How the models work

Each model estimates the fraction $B_k$ of the remaining voltage gap that the capacitor closes in one sample. The discrete state equation is

$$
v_{k+1} = (1-B_k)v_k + B_k u_k
$$

Here $v_k$ is the capacitor voltage and $u_k$ is the input voltage. A small $B_k$ keeps the next voltage close to its previous value. A larger $B_k$ moves it closer to the input. For example, with a 1 V capacitor voltage, a 5 V input and $B_k=0.25$, the next voltage is 2 V.

| Method | How it estimates the charging rate |
|:---|:---|
| Fixed | Fits one constant by least squares across all gate voltages. |
| Nonlinear least squares (NLS) | Fits a four-parameter sigmoid to represent the gate response. |
| Normalized least mean squares (NLMS) | Interpolates between nine gate points and scales each weight update by input energy. |
| Recursive least squares (RLS) | Uses the same nine points and accounts for correlations among the regressors when updating weights. |
| Mamba | Uses a compact Mamba-1-style selective state-space layer to predict a bounded rate from the current and previous gate voltages. |

## Training and tracking details

<details>
<summary><strong>Compare the classical models during training and testing</strong></summary>

![Convergence of classical estimators during training](Figures Results/01_training_convergence.png)

The adaptive methods count processed samples. NLS counts optimizer iterations. Their horizontal axes measure different quantities.

![Coefficient and voltage errors for the gate-dependent classical models on sequence 227](Figures Results/05_adaptive_tracking_detail.png)

The large early NLMS voltage error makes the startup interval especially useful for comparing the fitted curves. The left panel uses pre-update coefficients, while the rollout on the right uses frozen weights.

Additional plots show [classical test metrics](Figures Results/02_test_metrics.png), [the classical voltage response](Figures Results/03_test_response.png) and [errors by waveform and elapsed time](Figures Results/04_test_waveforms_and_time.png).

</details>

<details>
<summary><strong>Inspect Mamba training, checkpoint selection and tracking</strong></summary>

![Mamba training and validation errors with a close-up of the optimizer transition](Figures Results/Mamba_training.png)

Training switched from Adam to L-BFGS after 120 updates. Iteration 155 gave the selected validation RMSE of 14.34 mV against measured targets. The main test table uses clean targets.

![Estimated charging rate across gate voltages and Mamba rollout error on sequence 227](Figures Results/Mamba_tracking.png)

Mamba follows the overall sigmoid shape. On sequence 227, the largest negative voltage error occurs in the first half-second. The later errors are smaller even as the input continues to change.

[Training history](results/mamba_history.csv) · [Saved checkpoint](results/mamba_rc.pt)

</details>

## Dataset and scope

The [included dataset](data/Adaptive_RC_State_Space_Dataset.csv) contains 256 simulated sequences of 384 transitions each, sampled every 10 ms. The original split assigns 192 sequences to training, 32 to validation and 32 to testing. Training uses measured signals. Clean reference values support evaluation.

The simulated gate response closely matches the sigmoid assumed by NLS. This helps explain its strong performance. The comparison covers one synthetic dataset and one Mamba training seed. It does not establish how the ranking would change on physical hardware or across training seeds.

## Reproduce the experiment

Both notebooks contain saved outputs. Open them on GitHub to inspect the results without running code.

For a local run, use Python 3.12 in a fresh virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

1. Open [01_Classical_RC.ipynb](01_Classical_RC.ipynb) and choose **Run All Cells** to fit the four classical models and export their predictions.
2. Run [02_Mamba_RC.ipynb](02_Mamba_RC.ipynb) to train on CPU, select the checkpoint and compare all five models. You can also run it directly using the [included baseline predictions](results/test_predictions.csv).
3. Compare [per-sample predictions](results/all_predictions.csv) with [aggregate metrics](results/all_metrics.csv). Filter the metrics by `waveform = All` to reproduce the first table.

Rerunning the notebooks replaces the corresponding saved results. PyTorch builds and hardware can affect training results.
