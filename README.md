# Jena Weather Time-Series Forecasting Using LSTM and CNN

An academic deep learning project comparing recurrent and convolutional architectures for 24-hour-ahead temperature forecasting using historical weather measurements. Includes a persistence benchmark, a NumPy implementation of recurrent computation, Keras RNN demonstrations, checkpoint-based evaluation and dropout regularization.

## Dataset

The [Jena Climate 2009–2016 dataset](https://s3.amazonaws.com/keras-datasets/jena_climate_2009_2016.csv.zip) contains 420,451 observations at nominal 10-minute intervals, with 14 numerical weather variables including temperature, pressure, humidity and wind measurements. Temperature in degrees Celsius is the regression target. The notebook downloads the dataset automatically; the dataset is not bundled in this repository.

| Partition | Raw observations | Approximate share |
|---|---:|---:|
| Training | 210,225 | 50% |
| Validation | 105,112 | 25% |
| Test | 105,114 | 25% |

These are raw row counts before window generation, not counts of generated training examples.

## Methodology

1. Parse and visualize the weather measurements and temperature trends.
2. Split rows chronologically and normalize features using training-set means and standard deviations only. Keep the temperature target in its original units.
3. Generate sliding windows with `keras.utils.timeseries_dataset_from_array`: sample every sixth row, use 120 observations (roughly five days of hourly readings), and forecast 24 hours after the last input observation. The target offset from window start is 858 raw rows.
4. Compare a persistence benchmark (last observed temperature) with neural forecasting models.
5. Train with MSE loss and MAE metric; save best checkpoints according to validation loss.
6. Explore NumPy recurrence, SimpleRNN sequence outputs and stacked recurrent layers.
7. Investigate recurrent dropout and output dropout to improve validation performance.

Input batch shape: `(256, 120, 14)`; target batch shape: `(256,)` (full batches).

## Model architectures

| Model | Architecture | Optimizer | Epochs |
|---|---|---|---:|
| Persistence | Last observed temperature | N/A | N/A |
| LSTM + Dense | LSTM(64) → Dense(16, ReLU) → Dense(1) | RMSprop | 10 |
| 1D CNN | Conv1D(16, 32) → MaxPool(3) → Conv1D(16, 16) → MaxPool(3) → Conv1D(16, 4) → GlobalMaxPool → Dense(1) | Adam | 12 |
| Simple LSTM | LSTM(32) → Dense(1) | Adam | 12 |
| Regularized LSTM | LSTM(64, recurrent_dropout=0.3) → Dropout(0.4) → Dense(1) | Adam | 12 |

All Conv1D layers use ReLU. All neural models use MSE loss and MAE metric, with batch size 256. The NumPy RNN, Keras SimpleRNN examples and unrolled LSTM are educational demonstrations, not additional evaluated models.

## Recorded experimental results

| Model | Best validation MAE (°C) | Final validation MAE (°C) | Test MAE (°C) |
|---|---:|---:|---:|
| Persistence | 2.44 | 2.44 | 2.62 |
| LSTM + Dense | 2.4582 | 2.8899 | 2.60 |
| 1D CNN | 2.9845 | 3.4690 | 3.06 |
| Simple LSTM | 2.3708 | 2.6506 | 2.57 |
| Regularized LSTM | 2.2770 | 2.3116 | Not evaluated |

The simple LSTM produced the lowest recorded test MAE, approximately 1.9% lower than the persistence baseline (using rounded values). The dropout-regularized LSTM achieved the lowest validation MAE at epoch 9. Its test score is unknown. Checkpoints were selected by validation MSE, not necessarily minimum MAE. All results are saved historical outputs; no independent retraining has been performed.

## Technology stack

Python, NumPy, Matplotlib, TensorFlow, Keras Functional API, SimpleRNN, LSTM, Conv1D, Adam, RMSprop, ModelCheckpoint, Google Colab, Jupyter Notebook.

## Run locally

Use a Python environment supported by your TensorFlow release (Python 3.11 is a reasonable starting point). From this project folder:

```bash
python -m pip install -r requirements.txt
jupyter notebook Jena_Weather_Forecasting.ipynb
```

Alternatively, open the notebook in Google Colab and execute cells in order. An internet connection is required for the initial dataset download. A GPU is recommended, particularly for the regularized LSTM; recurrent dropout can significantly slow training. The dependencies are unpinned because the original runtime versions are not recorded or independently verified. Checkpoints are generated locally and excluded from Git.

## Limitations and future improvements

- **Split boundary leakage risk:** input window index limits do not guarantee the shifted target stays inside the training or validation partition. Construct each window and target within the intended chronological split, then rerun the benchmark and all neural models. The existing recorded results are provisional.
- Evaluate the best regularized LSTM checkpoint on an untouched test set after validation-only selection.
- Set reproducible seeds and record exact package versions.
- Add early stopping and aligned model-selection metrics, forecast-versus-actual charts, residual analysis and walk-forward validation.
- Verify timestamp continuity and handle missing or invalid sensor readings explicitly.
- Refactor model training and persist preprocessing statistics for inference.

## Portfolio edition notes

The original model and preprocessing code, saved training outputs and plots are retained. The data download cell was replaced with an idempotent Python implementation and its stale output cleared. The concluding Markdown was corrected to distinguish validation and test metrics. No models were retrained and the split-boundary issue has not been repaired.

## Professional relevance

Sequential feature engineering, recurrent neural networks, regression metrics and model validation are transferable to financial transaction sequence analysis, risk modeling, operational forecasting and predictive maintenance. This is an academic weather forecasting project, not a claim of deployment in any client environment.

## Author

Sowmya Thokala — Academic Deep Learning Project, 2024.
