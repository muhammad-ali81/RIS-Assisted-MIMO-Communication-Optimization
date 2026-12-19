
import numpy as np
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split

# ==========================================
# 1. CONFIGURATION
# ==========================================

NT = 2
NR = 2
N_RIS = 8
SNR_DB = 10

np.random.seed(123)

print("=" * 60)
print("AI-BASED RIS PERFORMANCE EVALUATION")
print("=" * 60)

# ==========================================
# 2. LOAD DATASET AND TRAINED MODEL
# ==========================================

df = pd.read_csv("dataset/ris_training_data.csv")

X = df.iloc[:, 0:72].values
phases = df.iloc[:, 72:80].values

model = joblib.load("models/ris_ai_model.pkl")
scaler = joblib.load("models/ris_scaler.pkl")

# Same test split used during training
X_train, X_test, phase_train, phase_test = train_test_split(
    X,
    phases,
    test_size=0.20,
    random_state=42
)

X_test_scaled = scaler.transform(X_test)

print("\nTest samples:", len(X_test))

# ==========================================
# 3. ACHIEVABLE RATE
# ==========================================

def calculate_rate(H):

    snr = 10 ** (SNR_DB / 10)

    matrix = (
        np.eye(NR)
        + (snr / NT) * (H @ H.conj().T)
    )

    _, logdet = np.linalg.slogdet(matrix)

    return logdet / np.log(2)


# ==========================================
# 4. MATHEMATICAL RIS OPTIMIZATION
# ==========================================

def optimize_ris(H_direct, G, H_ris):

    best_phases = np.zeros(N_RIS)
    best_rate = calculate_rate(H_direct)

    candidates = np.arange(8) * (2 * np.pi / 8)

    for iteration in range(5):

        for element in range(N_RIS):

            for phase in candidates:

                trial = best_phases.copy()
                trial[element] = phase

                theta = np.diag(np.exp(1j * trial))

                H = H_direct + H_ris @ theta @ G

                rate = calculate_rate(H)

                if rate > best_rate:
                    best_rate = rate
                    best_phases = trial.copy()

    return best_phases, best_rate


# ==========================================
# 5. EVALUATE FOUR CONFIGURATIONS
# ==========================================

results = []

for i, features in enumerate(X_test):

    # Reconstruct complex channels
    H_direct = (
        features[0:4].reshape(NR, NT)
        + 1j * features[4:8].reshape(NR, NT)
    )

    G = (
        features[8:24].reshape(N_RIS, NT)
        + 1j * features[24:40].reshape(N_RIS, NT)
    )

    H_ris = (
        features[40:56].reshape(NR, N_RIS)
        + 1j * features[56:72].reshape(NR, N_RIS)
    )

    # A. No RIS
    rate_no_ris = calculate_rate(H_direct)

    # B. Random RIS
    random_phases = np.random.uniform(
        0, 2 * np.pi, N_RIS
    )

    theta_random = np.diag(np.exp(1j * random_phases))

    H_random = H_direct + H_ris @ theta_random @ G

    rate_random = calculate_rate(H_random)

    # C. Mathematical optimized RIS
    optimal_phases, rate_optimized = optimize_ris(
        H_direct, G, H_ris
    )

    # D. AI-based RIS classification
    predicted_classes = model.predict(
        X_test_scaled[i:i+1]
    )[0]

    # Convert class labels into phase angles
    ai_phases = predicted_classes * (2 * np.pi / 8)

    theta_ai = np.diag(np.exp(1j * ai_phases))

    H_ai = H_direct + H_ris @ theta_ai @ G

    rate_ai = calculate_rate(H_ai)

    results.append([
        rate_no_ris,
        rate_random,
        rate_optimized,
        rate_ai
    ])

    if (i + 1) % 100 == 0:
        print(f"Evaluated {i+1}/{len(X_test)} samples")


# ==========================================
# 6. AVERAGE PERFORMANCE
# ==========================================

results = np.array(results)

labels = [
    "No RIS",
    "Random RIS",
    "Mathematical Optimized RIS",
    "AI-Based RIS"
]

average_rates = np.mean(results, axis=0)

print("\n" + "=" * 60)
print("AVERAGE PERFORMANCE COMPARISON")
print("=" * 60)

for label, rate in zip(labels, average_rates):
    print(f"{label}: {rate:.4f} bits/s/Hz")


# ==========================================
# 7. PERFORMANCE IMPROVEMENTS
# ==========================================

ai_gap = (
    (average_rates[2] - average_rates[3])
    / average_rates[2]
) * 100

ai_vs_no_ris = (
    (average_rates[3] - average_rates[0])
    / average_rates[0]
) * 100

print("\nAI Performance Gap from Mathematical Optimizer:")
print(f"{ai_gap:.2f}%")

print("\nAI Improvement over No RIS:")
print(f"{ai_vs_no_ris:.2f}%")


# ==========================================
# 8. SAVE RESULTS
# ==========================================

os.makedirs("results", exist_ok=True)

df_results = pd.DataFrame(
    results,
    columns=[
        "No_RIS",
        "Random_RIS",
        "Mathematical_Optimized_RIS",
        "AI_Based_RIS"
    ]
)

df_results.to_csv(
    "results/ai_performance_results.csv",
    index=False
)

summary = pd.DataFrame({
    "Configuration": labels,
    "Average_Achievable_Rate": average_rates
})

summary.to_csv(
    "results/ai_performance_summary.csv",
    index=False
)

print("\nResults saved:")
print("results/ai_performance_results.csv")
print("results/ai_performance_summary.csv")

print("\nEVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 60)
