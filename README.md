# Coupon Purchase Prediction

Machine learning project for predicting coupon purchase behavior with a training pipeline and a Streamlit dashboard for interactive inference.

## Features

- Build training data from raw coupon/user CSV files.
- Train classical ML and neural models for coupon purchase prediction.
- Save trained artifacts (scaler, models, experiment results) to `models/`.
- Serve an interactive Streamlit dashboard for custom inference and analytics.
- Preserve uncertain legacy helper scripts in `archive/` instead of deleting them.

## Project Structure

```text
CouponPrediction/
├── app/
│   └── streamlit_app.py
├── archive/
│   ├── src_legacy_gpu_test.py
│   └── src_legacy_test.py
├── data/
│   ├── raw/
│   └── train_dataset.csv
├── models/
│   ├── .gitkeep
│   ├── experiment_comparison_epochs.csv
│   ├── model.pkl
│   ├── hybrid_model_safe.pkl
│   └── ... generated model artifacts
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── predict.py
│   ├── train.py
│   └── utils.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- PyTorch
- XGBoost
- Streamlit
- Altair

## Installation

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1) Build the Training Dataset

```bash
python src/data_loader.py
```

### 2) Train Models

```bash
python src/train.py
```

Training artifacts are written to `models/`.
Primary artifacts expected by the dashboard are `scaler.pkl`, `stacking_model.pkl`, and `mlp_model.pth`.

### 3) Run the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

## Example Workflow

1. Prepare raw CSVs in `data/raw/`.
2. Run `python src/data_loader.py`.
3. Run `python src/train.py`.
4. Launch UI with `streamlit run app/streamlit_app.py`.
5. Use the dashboard tabs for overview, custom prediction, analytics, and model comparison.
