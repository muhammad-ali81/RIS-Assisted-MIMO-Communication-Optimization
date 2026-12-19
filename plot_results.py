
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ==========================================
# 1. LOAD RESULTS
# ==========================================

df = pd.read_csv("results/ai_performance_results.csv")

os.makedirs("results", exist_ok=True)

labels = [
    "No RIS",
    "Random RIS",
    "Mathematical RIS",
    "AI-Based RIS"
]

columns = [
    "No_RIS",
    "Random_RIS",
    "Mathematical_Optimized_RIS",
    "AI_Based_RIS"
]

rates = [df[col].mean() for col in columns]

# ==========================================
# 2. BAR CHART
# ==========================================

plt.figure(figsize=(10, 6))

bars = plt.bar(labels, rates)

plt.title(
    "RIS-Assisted MIMO Performance Comparison",
    fontsize=14
)

plt.xlabel("Communication Configuration")
plt.ylabel("Average Achievable Rate (bits/s/Hz)")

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
    "results/ris_performance_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# 3. AI VS MATHEMATICAL OPTIMIZER
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    df["Mathematical_Optimized_RIS"],
    label="Mathematical RIS",
    linewidth=2
)

plt.plot(
    df["AI_Based_RIS"],
    label="AI-Based RIS",
    linewidth=2
)

plt.title("AI vs Mathematical RIS Performance")

plt.xlabel("Test Sample")
plt.ylabel("Achievable Rate (bits/s/Hz)")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/ai_vs_mathematical.png",
    dpi=300
)

plt.close()

# ==========================================
# 4. FINAL MESSAGE
# ==========================================

print("=" * 55)
print("RESEARCH GRAPHS GENERATED SUCCESSFULLY!")
print("=" * 55)

print("Graph 1: results/ris_performance_comparison.png")
print("Graph 2: results/ai_vs_mathematical.png")

print("\nAverage Achievable Rates:")

for label, rate in zip(labels, rates):

    print(f"{label}: {rate:.4f} bits/s/Hz")

print("=" * 55)
