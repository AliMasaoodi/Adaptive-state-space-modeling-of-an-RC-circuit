# Adaptive RC voltage prediction

How well can a model predict capacitor voltage when the gate voltage changes the charging rate? This experiment compares five models on 256 simulated sequences of 384 samples each. Each step lasts 10 ms.

## Start here

Both notebooks include saved outputs and plots. Open them directly on GitHub to read the experiment.

1. [Classical RC models](01_Classical_RC.ipynb) checks the data, fits the fixed and nonlinear least squares (NLS) models, tunes normalized LMS and recursive least squares, and evaluates all four models.
2. [Mamba and the five-model comparison](02_Mamba_RC.ipynb) trains a compact Mamba-1-style PyTorch model on CPU, selects a validation checkpoint and compares all five methods.

## Run locally

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open each notebook in order and choose **Run All Cells**. Notebook 2 can also use the included baseline predictions. Rerunning replaces the corresponding results. The dataset is included in [data](data/).

## Results

The original split contains 192 training, 32 validation and 32 test sequences. Each model predicts the fraction of the voltage gap the capacitor closes per sample. One-step prediction starts from each measured voltage. A rollout uses only the initial measured voltage, then feeds predictions back for 384 steps using the recorded gate and input.

| Model | One-step RMSE (mV) | Rollout RMSE (mV) |
| --- | ---: | ---: |
| Fixed | 122.41 | 544.04 |
| NLS | 9.15 | 1.80 |
| NLMS | 9.46 | 26.71 |
| RLS | 9.22 | 3.11 |
| Mamba | 10.13 | 39.38 |

NLS had the lowest rollout error against the clean simulated voltage. Mamba reduced rollout RMSE by 92.76% relative to the fixed model. These results cover one synthetic dataset and one Mamba training seed. Training may vary with the PyTorch build and hardware.

![Test errors for all five models](results/figures/Five_model_metrics.png)

[All ten figures](results/figures/) · [Metrics by waveform](results/all_metrics.csv) · [Mamba training history](results/mamba_history.csv)
