
import numpy as np
import matplotlib.pyplot as plt
import os

# =============================================
# 1. SYSTEM CONFIGURATION
# =============================================

NT = 2
NR = 2
N_RIS = 8

SNR_DB = 10

np.random.seed(42)

print("=" * 55)
print("AI-BASED RIS-ASSISTED MIMO COMMUNICATION SYSTEM")
print("=" * 55)


# =============================================
# 2. CHANNEL GENERATION
# =============================================

def generate_channel(rows, cols):

    return (
        np.random.randn(rows, cols)
        + 1j * np.random.randn(rows, cols)
    ) / np.sqrt(2)


# Direct channel: Base Station to User
H_direct = generate_channel(NR, NT)

# Base Station to RIS
G = generate_channel(N_RIS, NT)

# RIS to User
H_ris = generate_channel(NR, N_RIS)


# =============================================
# 3. ACHIEVABLE RATE CALCULATION
# =============================================

def calculate_rate(H):

    snr = 10 ** (SNR_DB / 10)

    matrix = (
        np.eye(NR)
        + (snr / NT) * (H @ H.conj().T)
    )

    sign, logdet = np.linalg.slogdet(matrix)

    return logdet / np.log(2)


# =============================================
# 4. NO RIS PERFORMANCE
# =============================================

rate_no_ris = calculate_rate(H_direct)


# =============================================
# 5. RANDOM RIS PERFORMANCE
# =============================================

random_phases = np.random.uniform(
    0, 2 * np.pi, N_RIS
)

theta_random = np.diag(
    np.exp(1j * random_phases)
)

H_random = (
    H_direct
    + H_ris @ theta_random @ G
)

rate_random = calculate_rate(H_random)


# =============================================
# 6. RIS PHASE SHIFT OPTIMIZATION
# =============================================

def optimize_ris():

    best_phases = np.zeros(N_RIS)

    best_rate = calculate_rate(H_direct)

    candidates = np.linspace(
        0, 2 * np.pi, 8, endpoint=False
    )

    for iteration in range(3):

        for element in range(N_RIS):

            for phase in candidates:

                trial = best_phases.copy()

                trial[element] = phase

                theta = np.diag(
                    np.exp(1j * trial)
                )

                H = (
                    H_direct
                    + H_ris @ theta @ G
                )

                rate = calculate_rate(H)

                if rate > best_rate:

                    best_rate = rate

                    best_phases = trial.copy()

    return best_phases, best_rate


optimized_phases, rate_optimized = optimize_ris()


# =============================================
# 7. PERFORMANCE IMPROVEMENT
# =============================================

improvement = (
    (rate_optimized - rate_no_ris)
    / rate_no_ris
) * 100


# =============================================
# 8. DISPLAY RESULTS
# =============================================

print("\nSYSTEM CONFIGURATION")

print("Transmit Antennas:", NT)
print("Receive Antennas:", NR)
print("RIS Elements:", N_RIS)
print("SNR:", SNR_DB, "dB")


print("\nPERFORMANCE COMPARISON")

print(
    "No RIS:",
    round(rate_no_ris, 4),
    "bits/s/Hz"
)

print(
    "Random RIS:",
    round(rate_random, 4),
    "bits/s/Hz"
)

print(
    "Optimized RIS:",
    round(rate_optimized, 4),
    "bits/s/Hz"
)

print(
    "\nImprovement over No RIS:",
    round(improvement, 2),
    "%"
)

print("\nOPTIMIZED RIS PHASE SHIFTS")

print(np.round(optimized_phases, 3))


# =============================================
# 9. CREATE RESULTS DIRECTORY
# =============================================

os.makedirs("results", exist_ok=True)


# =============================================
# 10. PERFORMANCE COMPARISON GRAPH
# =============================================

labels = [
    "No RIS",
    "Random RIS",
    "Optimized RIS"
]

rates = [
    rate_no_ris,
    rate_random,
    rate_optimized
]

plt.figure(figsize=(10, 6))

bars = plt.bar(labels, rates)

plt.title(
    "RIS-Assisted MIMO Performance Comparison"
)

plt.xlabel("Communication Configuration")

plt.ylabel("Achievable Rate (bits/s/Hz)")

plt.grid(axis="y", alpha=0.3)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    "results/performance_comparison.png",
    dpi=300
)

plt.show()


# =============================================
# 11. SAVE RESULTS TO CSV
# =============================================

import pandas as pd

results_df = pd.DataFrame({
    "Configuration": labels,
    "Achievable_Rate": rates
})

results_df.to_csv(
    "results/performance_results.csv",
    index=False
)


# =============================================
# 12. FINAL STATUS
# =============================================

print("\n" + "=" * 55)

print("SIMULATION COMPLETED SUCCESSFULLY!")

print("Graph saved: results/performance_comparison.png")

print("CSV saved: results/performance_results.csv")

print("=" * 55)
