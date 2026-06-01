# Water Potability Prediction — Probabilistic Graph Networks & Naive Bayes

- `water_potability_analysis.ipynb` (main notebook)
- `outputs/results.json`
- `outputs/figures/*.png`

## Setup

From the `water-potability-project/` folder:

```bash
python -m pip install -r requirements.txt
```

## Dataset

This project uses Kaggle dataset `adityakadiwal/water-potability`.

The notebook downloads it automatically using `kagglehub` and copies
`water_potability.csv` into `data/`.

## Run

Open and run the notebook top-to-bottom:
- `water_potability_analysis.ipynb`

Notes:
- Random seed is fixed to **42** for reproducibility.
- The notebook uses **800 samples** (sampled deterministically) to meet the course requirement while keeping runtime fast.

