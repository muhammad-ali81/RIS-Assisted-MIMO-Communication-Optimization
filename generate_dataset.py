
import numpy as np
import pandas as pd
import os

# ==========================================
# 1. SYSTEM CONFIGURATION
# ==========================================

NT = 2
NR = 2
N_RIS = 8
SNR_DB = 10
NUM_SAMPLES = 5000

np.random.seed(42)

# ==========================================
# 2. CHANNEL GENERATION
# ==========================================

def generate_channel(rows, cols):
    return (
        np.random.randn(rows, cols)
        + 1j * np.random.randn(rows, cols)
    ) / np.sqrt(2)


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
# 4. RIS OPTIMIZATION
# ==========================================

def optimize_ris(H_direct, G, H_ris):

    best_phases = np.zeros(N_RIS)
    best_rate = calculate_rate(H_direct)

    candidates = np.linspace(
        0, 2 * np.pi, 8, endpoint=False
    )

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
# 5. DATASET GENERATION
# ==========================================

dataset = []

print("=" * 55)
print("RIS AI TRAINING DATASET GENERATION")
print("=" * 55)

for sample in range(NUM_SAMPLES):

    H_direct = generate_channel(NR, NT)

    G = generate_channel(N_RIS, NT)

    H_ris = generate_channel(NR, N_RIS)

    phases, rate = optimize_ris(
        H_direct, G, H_ris
    )

    # Input: real and imaginary channel components
    features = np.concatenate([
        H_direct.real.flatten(),
        H_direct.imag.flatten(),
        G.real.flatten(),
        G.imag.flatten(),
        H_ris.real.flatten(),
        H_ris.imag.flatten()
    ])

    # Output: optimal phase shifts
    row = np.concatenate([
        features,
        phases,
        [rate]
    ])

    dataset.append(row)

    if (sample + 1) % 50 == 0:
        print(f"Generated {sample + 1}/{NUM_SAMPLES} samples")


# ==========================================
# 6. SAVE DATASET
# ==========================================

os.makedirs("dataset", exist_ok=True)

feature_columns = (
    [f"feature_{i}" for i in range(72)]
    + [f"phase_{i}" for i in range(N_RIS)]
    + ["optimized_rate"]
)

df = pd.DataFrame(
    dataset,
    columns=feature_columns
)

df.to_csv(
    "dataset/ris_training_data.csv",
    index=False
)

print("\nDataset generation completed!")
print("Total samples:", len(df))
print("Total columns:", len(df.columns))
print("Saved: dataset/ris_training_data.csv")
print("=" * 55)
