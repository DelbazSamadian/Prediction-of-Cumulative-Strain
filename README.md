# Prediction of Cumulative Strain in Fine-Grained Offshore Marine Sediments

This repository provides a pretrained Artificial Neural Network (ANN) model and a desktop graphical user interface (GUI) for predicting cumulative cyclic strain in fine-grained offshore marine sediments.

The GUI is designed for general use: users enter their own soil and loading parameters directly. No test Excel file is required.

## Repository contents

- `ANN_GUI.py` — desktop GUI for manual prediction
- `ann_model.pth` — trained PyTorch ANN model
- `ann_x_scaler.joblib` — fitted input scaler
- `ann_y_scaler.joblib` — fitted target scaler
- `ann_feature_cols.json` — model input feature order
- `ann_model_metadata.json` — model architecture, transformation and performance metadata
- `requirements.txt` — Python dependencies
- `LJMU Logo.png` — optional GUI logo

## Model inputs

The ANN uses eight input variables:

1. Mean effective confining pressure, `Confining_pressure (kPa)`
2. Cyclic stress ratio, `CSR`
3. Natural density, `Natural_density (kg/m3)`
4. Water content, `Water_content (%)`
5. Liquid limit, `Liquid_limit (%)`
6. Plastic limit, `Plastic_limit (%)`
7. Plasticity index, `Plasticity_index`
8. Number of loading cycles, entered by the user as `N_cycles`

The GUI automatically converts raw `N_cycles` to:

```text
log10_N_cycles = log10(N_cycles)
```

before prediction.

## Model output

The ANN was trained on the transformed target:

```text
y_log10 = log10(Cumulative_strain + 1e-6)
```

The GUI converts the ANN output back to cumulative strain using:

```text
Cumulative_strain = 10**y_log10 - 1e-6
```

The prediction is displayed both as decimal strain and as percentage strain.

## Installation

Python 3.10+ is recommended.

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Run the GUI

Keep all required model files in the same folder as `ANN_GUI.py`, then run:

```bash
python ANN_GUI.py
```

The GUI will open in a desktop window. Enter your own input parameters and select **Predict**.

## Required files for prediction

These files must remain together:

```text
ANN_GUI.py
ann_model.pth
ann_x_scaler.joblib
ann_y_scaler.joblib
ann_feature_cols.json
```

`ann_model_metadata.json` and `LJMU Logo.png` are recommended but not required for the numerical prediction itself.

## Important note on model use

The ANN should be used within the context of the soil and loading conditions represented in the model-development data. Predictions for substantially different soil types or loading conditions should be independently validated before engineering use.

The model-development metadata reports the following validation performance on the development split:

- R² = 0.9947
- RMSE = 0.001149
- MAE = 0.000500

These values describe the validation data used during model development and should not be interpreted as guaranteed performance on completely independent datasets.

## Authors

Developed by:

- Delbaz Samadian
- Maria Ferentinou
- Michaela Gkantou
- Georgios Nikitas

Liverpool John Moores University (LJMU), School of Engineering and Built Environment.

## Citation

If you use this repository in research, please cite the associated publication once the final bibliographic details and DOI are available.
