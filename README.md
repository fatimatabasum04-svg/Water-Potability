#  Water Potability Prediction
## Probabilistic Graph Networks & Naive Bayes

A machine learning project that predicts whether drinking water is safe for human consumption using **Gaussian Naive Bayes** — implemented both from scratch and via scikit-learn — alongside **Bayesian Network** modeling to capture probabilistic dependencies between water quality features.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Features](#features)
- [Methodology](#methodology)
- [Results](#results)
- [Visualizations](#visualizations)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Setup & Installation](#setup--installation)
- [Running the Notebook](#running-the-notebook)
- [Reproducibility](#reproducibility)

## Overview

Access to safe drinking water is a global public health concern. This project applies probabilistic machine learning techniques to classify water samples as **potable (1)** or **non-potable (0)** based on nine physicochemical measurements. The key goals are:

- Build a Gaussian Naive Bayes classifier **from scratch** and verify it against scikit-learn's implementation
- Model conditional dependencies between water quality features using a **Bayesian Network**
- Identify which features contribute most to potability and evaluate whether feature selection improves accuracy
- Visualize data distributions, correlations, and information flow through the network

## Dataset

The project uses the Kaggle dataset [`adityakadiwal/water-potability`](https://www.kaggle.com/datasets/adityakadiwal/water-potability), which contains 3,276 water sample records.

The notebook downloads it automatically using `kagglehub` and saves it as `water_potability.csv`. An **800-sample stratified subset** (random seed 42) is used for analysis to meet course requirements while keeping runtime fast.

| Column | Description |
|---|---|
| `ph` | pH value of the water (0–14) |
| `Hardness` | Calcium and magnesium concentration (mg/L) |
| `Solids` | Total dissolved solids (ppm) |
| `Chloramines` | Chloramines concentration (ppm) |
| `Sulfate` | Sulfate concentration (mg/L) |
| `Conductivity` | Electrical conductivity (μS/cm) |
| `Organic_carbon` | Total organic carbon (ppm) |
| `Trihalomethanes` | Trihalomethane concentration (μg/L) |
| `Turbidity` | Water clarity measure (NTU) |
| `Potability` | Target label: 1 = potable, 0 = not potable |

## Features

- **Gaussian Naive Bayes from scratch** — manual implementation using class-conditional Gaussian likelihoods and log-probability summation
- **scikit-learn GaussianNB** — used as a reference to validate the scratch implementation
- **Bayesian Network (domain-driven)** — hand-crafted structure encoding known water chemistry relationships
- **Bayesian Network (data-driven)** — structure learned from the data to compare with the domain model
- **Feature selection** — correlation heatmap + domain knowledge used to remove redundant features, with accuracy delta reported
- **Visualization suite** — distributions, correlation heatmap, confusion matrices, feature comparison, and information flow probabilities

## Methodology

### 1. Exploratory Data Analysis
- Distribution plots for all 9 features, split by potability class
- Pearson correlation heatmap to identify inter-feature dependencies
- Missing value handling via median imputation

### 2. Gaussian Naive Bayes (from scratch)
For each feature `x` and class `c`:

```
P(x | c) = (1 / √(2π σ²)) × exp(−(x − μ)² / (2σ²))
```

Final class prediction uses log-probabilities to avoid underflow:

```
ŷ = argmax_c [ log P(c) + Σ log P(xᵢ | c) ]
```

### 3. Naive Bayes (scikit-learn)
`GaussianNB` from scikit-learn is fitted on the same train/test split (stratified, 80/20) and compared against the scratch implementation.

### 4. Bayesian Network
Two network structures are built using `networkx`:

- **Domain-driven** — edges encoded from water chemistry knowledge (e.g. Solids → Conductivity, Chloramines → Trihalomethanes)
- **Data-driven** — structure inferred from correlation patterns in the data

Conditional probability tables (CPTs) are estimated by discretizing continuous features into bins.

### 5. Feature Selection
Features are removed based on two criteria:
- Pearson correlation above `|r| > 0.3` threshold
- Domain knowledge about chemical redundancy (e.g. `Hardness` and `Sulfate` are both proxies for dissolved ions)

Removed features: `Hardness`, `Sulfate`, `ph`  
Retained features: `Solids`, `Chloramines`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`

## Results

All metrics are from the 800-sample stratified subset with random seed 42.

| Model | Accuracy |
|---|---|
| Gaussian NB (scratch) | **66.87%** |
| Gaussian NB (scikit-learn) | **66.87%** |
| After feature removal | 61.87% (Δ = −5.0%) |

**Key observations from `results.json`:**

- The scratch and scikit-learn implementations achieve identical accuracy, validating the manual implementation
- The strongest inter-feature correlation on this subset was `Solids`–`Sulfate` (r = −0.227), below the |r| > 0.3 threshold; domain knowledge was used to supplement the statistical threshold
- Removing `Hardness`, `Sulfate`, and `ph` decreased accuracy by **5.0 percentage points**, suggesting these features carry independent signal despite chemical overlap

## Visualizations

All figures are committed to the repository root:

| File | Description |
|---|---|
| `feature_distributions.png` | Histogram of each feature by potability class |
| `correlation_heatmap.png` | Pearson correlation matrix across all features |
| `confusion_matrix_scratch.png` | Confusion matrix for the from-scratch NB model |
| `confusion_matrix_sklearn.png` | Confusion matrix for the scikit-learn NB model |
| `feature_comparison.png` | Accuracy comparison: all features vs. selected features |
| `bayesian_network.png` | Domain-driven Bayesian Network graph |
| `bayesian_network_data_driven.png` | Data-driven Bayesian Network graph |
| `information_flow_probabilities.png` | CPT probability flow visualization |

## Project Structure

```
Water-Potability/
├── water_potability_analysis.executed.ipynb   # Main executed notebook (all outputs included)
├── water_potability.csv                        # Dataset (downloaded by notebook via kagglehub)
├── results.json                                # Summary metrics and observations
├── requirements.txt                            # Python dependencies
├── bayesian_network.png                        # Domain-driven BN figure
├── bayesian_network_data_driven.png            # Data-driven BN figure
├── confusion_matrix_scratch.png
├── confusion_matrix_sklearn.png
├── correlation_heatmap.png
├── feature_comparison.png
├── feature_distributions.png
└── information_flow_probabilities.png
```

## Prerequisites

- Python 3.10+
- A Kaggle account and API credentials (for automatic dataset download via `kagglehub`)

To set up Kaggle credentials, place your `kaggle.json` file in `~/.kaggle/` (Linux/macOS) or `C:\Users\<username>\.kaggle\` (Windows), or set the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.

## Setup & Installation

**1. Clone the repository**

```bash
git clone https://github.com/fatimatabasum04-svg/Water-Potability.git
cd Water-Potability
```

**2. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

Dependencies:

```
numpy>=1.26
pandas>=2.2
matplotlib>=3.8
seaborn>=0.13
scikit-learn>=1.4
networkx>=3.2
kagglehub>=0.2
```

## Running the Notebook

Open and run all cells top-to-bottom:

```bash
jupyter notebook water_potability_analysis.executed.ipynb
```

The notebook will:
1. Download `water_potability.csv` automatically via `kagglehub` into `data/`
2. Preprocess and sample 800 records (stratified, seed 42)
3. Train and evaluate both Naive Bayes implementations
4. Build domain-driven and data-driven Bayesian Networks
5. Run feature selection and compare accuracy
6. Save all figures as `.png` files and write `results.json`

> The `.executed.ipynb` file already contains all cell outputs — you can review results without re-running if you prefer.

## Reproducibility

- Random seed is fixed to **42** throughout (train/test split, sampling)
- The 800-sample stratified subset is drawn deterministically, ensuring consistent results across runs
- All outputs (`results.json`, `.png` figures) in the repository were generated from the committed notebook with this seed


*Inferential Statistics course project — Water Potability Prediction using Probabilistic Graph Networks & Naive Bayes*
