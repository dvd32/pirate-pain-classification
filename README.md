# Pirate Pain Classification: Multivariate Time Series Classification

This repository contains the solution developed by Team **Polentoni** for the Artificial Neural Networks and Deep Learning (AN2DL) Course - First Challenge at Politecnico di Milano.

## Overview
This project tackles multivariate time series classification: predicting a subject's pain status — **no_pain, low_pain, or high_pain** — from temporal measurements of body joints and pain perception, collected from both ordinary people and pirates.

The dataset consists of **661 sequences**, each 160 timesteps long, with 38 features per timestep (a timestamp, 4 pain survey aggregations, 3 binary "missing body part" indicators, and 30 joint angle measurements). As specified in the competition rules, **pretrained models were forbidden**: all networks were trained entirely from scratch. Due to severe class imbalance (no_pain: 77.3%, low_pain: 14.2%, high_pain: 8.5%), models were evaluated using the **F1-Score**.

Our approach combined recurrent and convolutional architectures with ensemble methods, achieving a final test F1-Score of **0.9534**.

---

## Challenges
Initial exploratory data analysis revealed several critical issues:
*   **Severe Class Imbalance:** The majority class (`no_pain`) dominated the dataset, causing models to strongly underperform on `low_pain` and `high_pain` — a common issue in medical classification tasks.
*   **Redundant Features:** `joint_30` was constant across all sequences, and the three "missing body part" indicators (`n_legs`, `n_hands`, `n_eyes`) were highly correlated per subject.
*   **Overfitting:** Training F1 reached 1.0 early in training while validation performance stagnated, requiring extensive regularization.

## Data Preprocessing Pipeline
*   **Feature Cleaning:** Removed the constant `joint_30` feature and the timestamp column (temporal order is already implicit in sequence structure); kept only one representative "missing body part" feature to reduce redundancy.
*   **Normalization:** Min-max scaling, with all data cast to `float32`.
*   **Windowing:** Instead of feeding full 160-step sequences, we split each sequence into overlapping windows (best configuration: window size ≈ 100, stride 20–30) and aggregated predictions via majority voting (mode) across all windows of a sequence — this consistently outperformed using a single window's prediction.
*   **Imbalance Mitigation:** Compared weighted loss vs. basic oversampling (duplicating sequences to reach ~33% class representation); oversampling gave comparable or better results and was kept in the final pipeline.

## Model Architecture
We trained three complementary architectures from scratch, then combined them in a weighted ensemble:

*   **BiGRU (primary model):** Bidirectional GRU, tuned via grid search followed by Optuna hyperparameter optimization with k-fold cross-validation. Outperformed BiLSTM significantly (+0.18 F1) in early experiments, becoming the focus of our tuning effort.
*   **BiLSTM + Attention:** Bidirectional LSTM with an additive attention layer, letting the model weigh the most informative timesteps instead of relying only on the final hidden state.
*   **Conv1D:** A 1D convolutional network aimed at detecting local temporal patterns and spikes (e.g. sudden joint angle changes indicating injuries), adding architectural diversity to the ensemble.

## Training & Regularization
*   **Validation:** K-fold cross-validation with user-level splitting, to avoid leaking parts of the same subject's sequence across train/validation/test.
*   **Loss:** Weighted cross-entropy with label smoothing, to counteract class imbalance and reduce overconfident predictions.
*   **Regularization:** Dropout up to 0.4, L1 regularization up to 1×10⁻⁵, L2 regularization up to 5×10⁻³.
*   **Ensembling:** Final predictions combined via weighted probability averaging (BiGRU: 0.48, BiLSTM+Attention: 0.45, Conv1D: 0.07), balancing each model's individual strengths.

## Results
Ensembling all three architectures provided the most robust and best-performing solution.

| Model | Test F1 Score |
| :--- | :--- |
| BiLSTM (baseline) | 0.70 |
| Conv1D (standalone) | 0.913 |
| BiLSTM + Attention | 0.91 |
| BiGRU (optimized) | 0.935 |
| BiGRU + FFNN | 0.94 |
| BiGRU + BiLSTM ensemble | 0.946 |
| **BiGRU + BiLSTM + Conv1D (final ensemble)** | **0.9534** |

*No single architecture achieved satisfactory results independently — combining models with different inductive biases (recurrent for temporal dependencies, attention for adaptive focus, convolutional for local pattern detection) proved essential.*

---

## 👥 Team: Polentoni
[Vincenzo Picone](https://www.linkedin.com/in/vincenzo-piconee/)

[Alessio Pizzini](https://www.linkedin.com/in/alessio-pizzini-abb009252/)

[David Ravelli](https://www.linkedin.com/in/david-ravelli-2900a6252/)

[Davide Redaelli](https://www.linkedin.com/in/davide-redaelli-9a921023a/)

*Politecnico di Milano - AN2DL (November 2025)*
