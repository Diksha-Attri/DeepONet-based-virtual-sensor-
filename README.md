🚀 DeepONet-Based Virtual Sensor for Robust RUL Prediction (NASA C-MAPSS FD001)

This repository contains my full pipeline for building a DeepONet-based virtual sensor to reconstruct the corrupted sensor s9 in the NASA C-MAPSS FD001 dataset and evaluate its impact on Remaining Useful Life (RUL) prediction.

The workflow includes:

Simulating faulty/blocked sensor s9

Training a DeepONet virtual sensor

Preprocessing the dataset for transformer-based RUL prediction

Replacing corrupted s9 with reconstructed values

Training the RUL model

Visual comparison of RUL performance (baseline vs corrupted vs DeepONet)
├── FD001/                       # Clean original FD001 dataset
├── fd001faulty/                 # Corrupted FD001 dataset (s9 block corruption)
│
├── check_sensor_s9.py           # Utility for visualizing s9 corruption patterns
├── deeopnet.py                  # DeepONet model + training loop
├── faulty.py                    # Script to generate faulty (corrupted) s9 signals
├── model_training.py            # Transformer-based RUL model training
├── preprocess_fd001_14sensors.py# Preprocessing: normalization, windowing (14 sensors)
├── replace_s9_with_virtual.py   # Insert reconstructed s9 into dataset
│
├── RUL_comparison_plot.jpg      # Final comparison plot (baseline vs corrupted vs DeepONet)
├── RULplot.py                   # Script for generating RUL comparison plots
│
└── README.md
🔍 Project Overview

Industrial prognostics models often fail when critical sensors degrade or drop out.
This project solves that by using DeepONet to reconstruct missing or corrupted sensor data, enabling robust RUL prediction even under sensor failure.

Key Contributions

A full DeepONet implementation trained to reconstruct sensor s9 using other healthy sensors.

Realistic block corruption simulation to mimic real faulty sensors.

Integration with a Transformer-based RUL model.

Detailed comparison of RUL predictions across:

Clean data

Corrupted sensor data

DeepONet-reconstructed data
