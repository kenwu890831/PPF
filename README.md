# Predicting-passenger-flow-in-the-city-bus-system-across-the-COVID-19-pandemic

# ODDP

This repository contains the implementation of an **Origin–Destination Demand Prediction (ODDP)** model using **TensorFlow / Keras**.

The project includes:
- custom neural network layers
- model training script
- dataset loading utilities

## Files

- `layer.py` — custom layers such as residual blocks, gating, self-attention, and fusion modules
- `DPF.py` — main training and experiment script
- `data.py` — data loading and preprocessing functions

## Features

- OD demand prediction
- node feature learning
- edge feature learning
- multiple fusion methods
- support for different experimental settings

## Requirements

Install the main dependencies with:

```bash
pip install tensorflow keras numpy pandas matplotlib
```

## Usage

Run the training script:

```bash
python DPF.py
```

## Notes

- Please update the dataset paths in `data.py` before running the project.
- The code is designed for research and experiment purposes.

