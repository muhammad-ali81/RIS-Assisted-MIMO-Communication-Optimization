# RIS-Assisted MIMO Communication Optimization Using AI

## Project Overview

This project presents a preliminary simulation-based prototype for optimizing Reconfigurable Intelligent Surface (RIS)-assisted MIMO communication systems using mathematical optimization and Artificial Intelligence.

The prototype investigates how RIS phase-shift configurations can influence achievable communication rates and explores the potential of machine learning for predicting RIS configurations.

**Note:** This is a research-oriented simulation prototype, not a hardware deployment or a complete 6G implementation.

## Key Features

- RIS-assisted MIMO channel simulation.
- Comparison of No RIS, Random RIS, and optimized RIS configurations.
- Coordinate-search-based mathematical optimization.
- AI-based RIS phase prediction using a Multi-Layer Perceptron (MLP).
- Training dataset generation and model evaluation.
- Interactive Streamlit dashboard.
- Performance visualization and comparative analysis.

## System Configuration

| Parameter | Configuration |
|---|---|
| Transmit Antennas | 2 |
| Receive Antennas | 2 |
| RIS Elements | 8 |
| SNR | 10 dB |
| Dataset Samples | 5,000 |
| Input Features | 72 |
| AI Model | Multi-Output MLP Classifier |

## Performance Results

Preliminary evaluation on 1,000 held-out test samples:

| Method | Average Achievable Rate |
|---|---:|
| No RIS | 5.6051 bits/s/Hz |
| Random RIS | 10.8446 bits/s/Hz |
| Mathematical Optimization | 14.9906 bits/s/Hz |
| AI-Based RIS | 10.8285 bits/s/Hz |

The mathematical optimization baseline achieved the highest rate in this experiment. The initial AI model has not yet outperformed the mathematical optimization or random RIS baseline. These results highlight opportunities for further investigation into AI-based RIS configuration.

## Technologies Used

- Python
- NumPy
- SciPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit

## Project Structure

```text
RIS-Assisted-MIMO-Communication-Optimization/
│
├── app.py
├── main.py
├── generate_dataset.py
├── train_ai_model.py
├── evaluate_ai.py
├── plot_results.py
├── style.css
├── requirements.txt
│
├── dataset/
│   └── ris_training_data.csv
│
├── models/
│   ├── ris_ai_model.pkl
│   └── ris_scaler.pkl
│
└── results/
    ├── ai_performance_results.csv
    ├── ai_performance_summary.csv
    ├── ai_vs_mathematical.png
    └── ris_performance_comparison.png
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/muhammad-ali81/RIS-Assisted-MIMO-Communication-Optimization.git
```

### 2. Navigate to the project directory

```bash
cd RIS-Assisted-MIMO-Communication-Optimization
```

### 3. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
pip install streamlit
```

### 5. Launch the dashboard

```bash
streamlit run app.py
```

## Research Scope and Limitations

This implementation is an initial simulation prototype with simplified channel assumptions.

Current limitations include:

- Simplified IID complex Gaussian flat-fading channel model.
- Small-scale 2×2 MIMO configuration.
- Limited RIS elements.
- Discrete phase-shift optimization.
- No explicit modeling of path loss, Rician fading, mobility, imperfect CSI, or hardware impairments.
- Initial AI model performance requires further improvement.

## Future Research Directions

- Larger RIS configurations and MIMO systems.
- More realistic wireless channel models.
- Improved deep learning-based RIS phase optimization.
- Generalization across different channel conditions.
- Robust optimization under imperfect channel state information.

## Disclaimer

This repository contains a preliminary academic research prototype developed for experimentation and exploration of AI-assisted RIS optimization. Results are simulation-based and should not be interpreted as real-world deployment performance.
