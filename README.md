# Non-Stationary Spatiotemporal Time Series Forecasting

This repository contains research implementations, experiments, and mathematical models focused on **non-stationary spatiotemporal time series forecasting under distribution shifts**. 

The project bridges statistical inference, stochastic processes, and modern deep learning architectures to address temporal dynamics and spatial dependencies in real-world evolving systems.

## 🔬 Research Objectives
* **Distribution Shift Adaptation:** Developing normalization techniques and adaptive mechanisms to handle covariate and concept shifts over time.
* **Spatiotemporal Modeling:** Capturing complex spatial correlations alongside non-stationary temporal patterns.
* **Hybrid Architectures:** Integrating statistical time series foundations with deep learning models (e.g., Transformers, Graph Neural Networks).

## 📂 Repository Structure
├── data/ # Sample datasets and preprocessing scripts
├── models/ # Deep learning & statistical model architectures (PyTorch)
├── notebooks/ # Exploratory data analysis and experimental visualizations
├── utils/ # Evaluation metrics, normalization layers, and helper functions
├── main.py # Main training and evaluation pipeline
└── requirements.txt # Required Python dependencies

## 🛠️ Tech Stack & Tools
* **Language:** Python 3.x
* **Deep Learning:** PyTorch
* **Data Processing & Statistics:** NumPy, Pandas, Scikit-learn, Statsmodels
* **Visualization:** Matplotlib, Seaborn

## 🚀 Getting Started
To replicate the experiments locally:

git clone https://github.com
cd Non-Stationary-Time-Series-Forecasting
pip install -r requirements.txt

## 📈 Future Work
* Benchmarking adaptive normalization layers across multiple real-world spatiotemporal datasets.
* Incorporating uncertainty quantification for multi-step forecasting.
