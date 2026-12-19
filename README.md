# RIS-Assisted MIMO Communication Optimization Using AI

<p align="center">
  <a href="https://ris-assisted-mimo-optimization.streamlit.app/">
    <strong>🚀 Live Interactive Dashboard</strong>
  </a>
</p>

<p align="center">
  <a href="https://ris-assisted-mimo-optimization.streamlit.app/">Open Live Application</a>
  •
  <a href="https://github.com/muhammad-ali81/RIS-Assisted-MIMO-Communication-Optimization">GitHub Repository</a>
</p>

---

## Overview

This project presents a preliminary simulation-based prototype for exploring **AI-assisted optimization in Reconfigurable Intelligent Surface (RIS)-assisted MIMO communication systems**.

The implementation investigates the impact of RIS phase-shift configurations on achievable communication rates and compares mathematical optimization techniques with an initial machine learning-based approach.

An interactive Streamlit dashboard provides visual access to the simulation results, performance comparisons, dataset information, methodology, and research insights.

## Key Features

- RIS-assisted MIMO channel simulation.
- Comparison of communication performance with and without RIS.
- Random RIS phase configuration baseline.
- Mathematical optimization using coordinate search.
- AI-based RIS phase prediction using a Multi-Layer Perceptron (MLP).
- Training dataset generation and model evaluation.
- Interactive Streamlit dashboard.
- Performance graphs and comparative analysis.

## System Configuration

| Parameter | Configuration |
|---|---|
| Transmit Antennas | 2 |
| Receive Antennas | 2 |
| RIS Elements | 8 |
| Signal-to-Noise Ratio | 10 dB |
| Dataset Samples | 5,000 |
| Input Features | 72 |
| AI Architecture | Multi-Output MLP Classifier |

## Performance Evaluation

The initial evaluation was conducted using 1,000 held-out test samples.

| Optimization Approach | Average Achievable Rate |
|---|---:|
| No RIS | 5.6051 bits/s/Hz |
| Random RIS | 10.8446 bits/s/Hz |
| Mathematical Optimization | 14.9906 bits/s/Hz |
| AI-Based RIS | 10.8285 bits/s/Hz |

### Research Observations

The mathematical coordinate-search optimization achieved the highest average achievable rate in the preliminary evaluation.

The initial AI-based model has not yet outperformed the random RIS or mathematical optimization baselines. This provides an opportunity for further investigation into improved learning strategies and more effective RIS phase prediction.

## Performance Visualizations

### RIS Performance Comparison

![RIS Performance Comparison](results/ris_performance_comparison.png)

### AI-Based vs Mathematical Optimization

![AI vs Mathematical Optimization](results/ai_vs_mathematical.png)

## Technology Stack

- **Programming Language:** Python
- **Numerical Computing:** NumPy, SciPy
- **Data Processing:** Pandas
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib
- **Web Application:** Streamlit
- **Version Control:** Git and GitHub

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
    ├── ris_performance_comparison.png
    └── performance_results.csv
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/muhammad-ali81/RIS-Assisted-MIMO-Communication-Optimization.git
```

### 2. Navigate to the project directory

```bash
cd RIS-Assisted-MIMO-Communication-Optimization
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch the application

```bash
streamlit run app.py
```

## Research Scope and Limitations

This project is an initial simulation-based research prototype. It uses a simplified IID complex Gaussian flat-fading channel model.

Current limitations include:

- Small-scale 2×2 MIMO configuration.
- Limited number of RIS elements.
- Discrete phase-shift optimization.
- No explicit modeling of path loss, Rician fading, mobility, imperfect channel state information, or hardware impairments.
- Initial AI model performance requires further improvement.

The implementation is intended for research exploration and experimentation, rather than representing a complete Massive MIMO or real-world 6G deployment.

## Future Research Directions

- Scaling to larger MIMO and RIS configurations.
- Incorporating more realistic wireless channel models.
- Exploring advanced deep learning approaches for RIS phase optimization.
- Improving AI model generalization across channel conditions.
- Investigating robust optimization under imperfect channel state information.

## Author

**Muhammad Ali**

AI Engineer | Electrical Engineer | AI/ML Researcher

- **GitHub:** [muhammad-ali81](https://github.com/muhammad-ali81)
- **Project Repository:** [RIS-Assisted MIMO Communication Optimization](https://github.com/muhammad-ali81/RIS-Assisted-MIMO-Communication-Optimization)
- **Live Dashboard:** [Streamlit Application](https://ris-assisted-mimo-optimization.streamlit.app/)

---

*This repository contains a preliminary academic research prototype developed to explore AI-assisted optimization for RIS-assisted MIMO communication systems.*
