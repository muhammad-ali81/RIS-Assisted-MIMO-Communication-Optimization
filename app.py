
import os
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="RIS-MIMO Research Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

RESULTS_FILE = BASE_DIR / "results" / "ai_performance_results.csv"
SUMMARY_FILE = BASE_DIR / "results" / "ai_performance_summary.csv"
CSS_FILE = BASE_DIR / "style.css"


# ============================================================
# LOAD EXTERNAL CSS
# ============================================================

def load_css():
    if not CSS_FILE.exists():
        st.error("style.css file not found!")
        st.info("Please create style.css in the same folder as app.py.")
        st.stop()

    css = CSS_FILE.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


load_css()


# ============================================================
# LOAD RESULTS
# ============================================================

if not RESULTS_FILE.exists():
    st.error("Evaluation results CSV not found!")
    st.info(
        "Make sure results/ai_performance_results.csv "
        "exists in your project folder."
    )
    st.stop()

try:
    df = pd.read_csv(RESULTS_FILE)
except Exception as error:
    st.error(f"Could not read evaluation CSV: {error}")
    st.stop()

required = [
    "No_RIS",
    "Random_RIS",
    "Mathematical_Optimized_RIS",
    "AI_Based_RIS"
]

missing_columns = [
    column for column in required if column not in df.columns
]

if missing_columns:
    st.error(f"Required CSV columns are missing: {missing_columns}")
    st.stop()

for column in required:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=required).reset_index(drop=True)

if df.empty:
    st.error("No valid numeric evaluation results found.")
    st.stop()

means = df[required].mean()

name_map = {
    "No_RIS": "No RIS",
    "Random_RIS": "Random RIS",
    "Mathematical_Optimized_RIS": "Mathematical RIS",
    "AI_Based_RIS": "AI-Based RIS"
}

labels = [name_map[column] for column in required]
values = means.tolist()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("# 📡 RIS-MIMO")
st.sidebar.caption("WIRELESS COMMUNICATIONS • AI • 6G")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Performance Analysis",
        "Dataset & Methodology",
        "Research Insights"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Simulation Configuration")

st.sidebar.markdown("""
**Transmit Antennas:** 2

**Receive Antennas:** 2

**RIS Elements:** 8

**SNR:** 10 dB
""")

st.sidebar.divider()

st.sidebar.markdown("### Prototype Status")
st.sidebar.success("Simulation results loaded")

st.sidebar.caption(
    "Preliminary simulation prototype. "
    "Not a hardware deployment."
)


# ============================================================
# HERO SECTION
# ============================================================

hero_left, hero_right = st.columns([1.35, 1])

with hero_left:
    st.html("""
    <div class="hero">
        <div class="hero-kicker">
            WIRELESS COMMUNICATIONS • ARTIFICIAL INTELLIGENCE • 6G
        </div>

        <h1>
            RIS-Assisted MIMO<br>
            Communication Optimization
        </h1>

        <p>
            An interactive research prototype exploring
            Reconfigurable Intelligent Surfaces, MIMO channel
            performance and AI-based RIS phase prediction.
        </p>

        <div class="hero-footer">
            Python Simulation | RIS Optimization | Neural Networks
        </div>
    </div>
    """)

with hero_right:
    st.html("""
    <div class="diagram-card">
        <div class="diagram-flow">

            <div class="diagram-node">
                <div class="diagram-icon">📡</div>
                <div class="diagram-title">BASE STATION</div>
                <div class="diagram-subtitle">MIMO</div>
            </div>

            <div class="diagram-arrow">→</div>

            <div class="diagram-node">
                <div class="diagram-icon">▦</div>
                <div class="diagram-title">RIS PANEL</div>
                <div class="diagram-subtitle">Smart Surface</div>
            </div>

            <div class="diagram-arrow">→</div>

            <div class="diagram-node">
                <div class="diagram-icon">📱</div>
                <div class="diagram-title">USER</div>
                <div class="diagram-subtitle">Device</div>
            </div>

        </div>

        <div class="diagram-caption">
            Direct and RIS-reflected wireless communication links
        </div>
    </div>
    """)


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown("## Research Performance Overview")

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        (c1, "NO RIS", means["No_RIS"]),
        (c2, "RANDOM RIS", means["Random_RIS"]),
        (c3, "MATHEMATICAL RIS",
         means["Mathematical_Optimized_RIS"]),
        (c4, "AI-BASED RIS", means["AI_Based_RIS"])
    ]

    for col, title, value in cards:
        with col:
            st.html(f"""
            <div class="metric-card">
                <div class="metric-label">{title}</div>
                <div class="metric-value">{value:.2f}</div>
                <div class="metric-sub">
                    Achievable Rate (bits/s/Hz)
                </div>
            </div>
            """)

    st.write("")

    left, right = st.columns([1.25, 1])

    with left:
        st.markdown("### Average Achievable Rate")

        fig, ax = plt.subplots(figsize=(9, 5))

        colors = ["#7895b2", "#38a9d6", "#22c997", "#a78bfa"]

        bars = ax.bar(
            labels,
            values,
            color=colors,
            width=0.62
        )

        ax.set_ylabel("Achievable Rate (bits/s/Hz)")
        ax.set_title("RIS-Assisted MIMO Performance")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", rotation=12)

        fig.patch.set_facecolor("#10243b")
        ax.set_facecolor("#10243b")
        ax.tick_params(colors="#d4e5f5")
        ax.xaxis.label.set_color("#d4e5f5")
        ax.yaxis.label.set_color("#d4e5f5")
        ax.title.set_color("#ffffff")

        for spine in ax.spines.values():
            spine.set_color("#36536e")

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}",
                ha="center",
                va="bottom",
                color="white",
                fontweight="bold"
            )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("### Prototype Components")

        st.html("""
        <div class="section-note">

        <b>1. Wireless Channel Simulation</b><br>
        Direct MIMO and RIS-assisted channel modelling.

        <br><br>

        <b>2. RIS Phase Optimization</b><br>
        Random and coordinate-search phase configurations.

        <br><br>

        <b>3. AI-Based Prediction</b><br>
        Neural network predicts discrete RIS phase settings.

        <br><br>

        <b>4. Performance Evaluation</b><br>
        Achievable-rate comparison across configurations.

        </div>
        """)

    st.write("")
    st.markdown("### Preliminary Research Observation")

    ai_rate = means["AI_Based_RIS"]
    mathematical_rate = means["Mathematical_Optimized_RIS"]

    if ai_rate >= mathematical_rate:
        st.success(
            f"AI-Based RIS achieves {ai_rate:.4f} bits/s/Hz, "
            f"compared with {mathematical_rate:.4f} bits/s/Hz "
            "for the coordinate-search baseline."
        )
    else:
        st.warning(
            f"AI-Based RIS achieves {ai_rate:.4f} bits/s/Hz, "
            f"compared with {mathematical_rate:.4f} bits/s/Hz "
            "for the coordinate-search baseline. "
            "The current AI model has not yet outperformed "
            "the mathematical baseline."
        )

    st.caption(
        f"Evaluation samples: {len(df):,} | "
        "Source: ai_performance_results.csv"
    )


# ============================================================
# PAGE 2: PERFORMANCE ANALYSIS
# ============================================================

elif page == "Performance Analysis":

    st.markdown("## Interactive Performance Analysis")

    st.write(
        "Select the configurations you want to compare."
    )

    selected = st.multiselect(
        "Select configurations",
        required,
        default=required,
        format_func=lambda column: name_map[column]
    )

    if selected:

        st.markdown("### Achievable Rate Across Test Samples")

        chart_data = df[selected].rename(columns=name_map)

        st.line_chart(
            chart_data,
            height=350
        )

        st.markdown("### Rate Distribution")

        fig, ax = plt.subplots(figsize=(10, 5))

        box_data = [df[column].dropna() for column in selected]

        ax.boxplot(
            box_data,
            tick_labels=[name_map[column] for column in selected],
            showfliers=False,
            patch_artist=True
        )

        ax.set_ylabel("Achievable Rate (bits/s/Hz)")
        ax.set_title("Performance Distribution")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        fig.patch.set_facecolor("#10243b")
        ax.set_facecolor("#10243b")
        ax.tick_params(colors="#d4e5f5")
        ax.yaxis.label.set_color("#d4e5f5")
        ax.title.set_color("#ffffff")

        for spine in ax.spines.values():
            spine.set_color("#36536e")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Average Performance Comparison")

        summary = pd.DataFrame({
            "Configuration": [
                name_map[column] for column in selected
            ],
            "Average Achievable Rate": [
                means[column] for column in selected
            ]
        })

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True
        )

    else:
        st.info("Please select at least one configuration.")

    st.divider()

    st.download_button(
        label="⬇ Download Evaluation CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="ris_ai_performance_results.csv",
        mime="text/csv",
        width="stretch"
    )


# ============================================================
# PAGE 3: DATASET AND METHODOLOGY
# ============================================================

elif page == "Dataset & Methodology":

    st.markdown("## Dataset and Experimental Method")

    a, b, c = st.columns(3)

    a.metric("Generated Dataset Samples", "5,000")
    b.metric("Input Features", "72")
    c.metric("RIS Phase Outputs", "8")

    st.caption(
        f"Current evaluation results contain {len(df):,} "
        "valid test samples."
    )

    st.divider()

    st.markdown("### Input Feature Composition")

    feature_table = pd.DataFrame({
        "Channel Component": [
            "Direct Channel",
            "BS-to-RIS Channel",
            "RIS-to-User Channel"
        ],
        "Feature Count": [8, 32, 32]
    })

    st.dataframe(
        feature_table,
        width="stretch",
        hide_index=True
    )

    st.markdown("### Experimental Pipeline")

    pipeline = [
        (
            "01",
            "Channel Generation",
            "Generate complex Gaussian wireless channel realizations."
        ),
        (
            "02",
            "Rate Calculation",
            "Calculate MIMO achievable rate."
        ),
        (
            "03",
            "Phase Optimization",
            "Generate phase labels using coordinate-search optimization."
        ),
        (
            "04",
            "Model Training",
            "Train an AI classifier using 80% of the dataset."
        ),
        (
            "05",
            "Model Evaluation",
            "Evaluate predictions on the remaining 20%."
        ),
        (
            "06",
            "Performance Comparison",
            "Compare AI-based performance against other configurations."
        )
    ]

    for number, title, description in pipeline:
        st.html(f"""
        <div class="info-card" style="margin-bottom:10px;">
            <h4>{number} — {title}</h4>
            <p>{description}</p>
        </div>
        """)

    st.write("")

    st.markdown("### AI Model Configuration")

    model_col, detail_col = st.columns(2)

    with model_col:
        st.code("""
Model: MultiOutputClassifier + MLPClassifier

Hidden Layers: 128 → 64 → 32

Activation: ReLU

Optimizer: Adam

Input Features: 72

Outputs: 8 RIS phase predictions

Train/Test Split: 80% / 20%
        """)

    with detail_col:
        st.html("""
        <div class="section-note">
        <b>Learning Approach</b><br>
        The neural network learns RIS phase configurations
        from channel-related input features.

        <br><br>

        <b>Prediction Objective</b><br>
        Predict discrete phase settings for the RIS elements.

        <br><br>

        <b>Evaluation Objective</b><br>
        Compare the achievable rate of AI-based configurations
        with random and mathematical optimization baselines.
        </div>
        """)

    if SUMMARY_FILE.exists():

        st.divider()
        st.markdown("### Saved Evaluation Summary")

        try:
            summary_df = pd.read_csv(SUMMARY_FILE)

            st.dataframe(
                summary_df,
                width="stretch",
                hide_index=True
            )

        except Exception as error:
            st.warning(f"Could not read summary CSV: {error}")


# ============================================================
# PAGE 4: RESEARCH INSIGHTS
# ============================================================

elif page == "Research Insights":

    st.markdown("## Research Insights & Future Directions")

    st.markdown("### Current Implementation")

    st.markdown("""
    - Simplified RIS-assisted MIMO channel simulation.
    - Direct and reflected wireless channel paths.
    - Discrete RIS phase-shift optimization.
    - Initial neural-network phase prediction.
    - Achievable-rate evaluation and comparison.
    """)

    st.divider()

    st.markdown("### Current Limitations")

    limitations = [
        "Small configuration: 2 transmit antennas and 2 receive antennas.",
        "Only 8 RIS elements are simulated.",
        "IID complex Gaussian flat-fading channel model.",
        "No path loss, geometry, mobility or imperfect CSI.",
        "Coordinate search is a local-search baseline, not a guaranteed global optimum.",
        "AI model has not yet outperformed the mathematical baseline.",
        "No hardware implementation or real-world deployment."
    ]

    for item in limitations:
        st.markdown(f"- {item}")

    st.divider()

    st.markdown("### Potential Research Directions")

    research_col1, research_col2 = st.columns(2)

    with research_col1:

        st.html("""
        <div class="info-card">
            <h4>🤖 AI Optimization</h4>
            <p>
            Rate-aware AI optimization and improved learning
            approaches for RIS phase prediction.
            </p>
        </div>
        """)

        st.write("")

        st.html("""
        <div class="info-card">
            <h4>📡 Wireless Channel Modelling</h4>
            <p>
            More realistic channel modelling, path loss,
            geometry and mobility.
            </p>
        </div>
        """)

    with research_col2:

        st.html("""
        <div class="info-card">
            <h4>📶 Larger MIMO Systems</h4>
            <p>
            Larger MIMO arrays and more RIS elements
            for extended simulation experiments.
            </p>
        </div>
        """)

        st.write("")

        st.html("""
        <div class="info-card">
            <h4>🧠 Robust Optimization</h4>
            <p>
            RIS optimization under imperfect channel
            state information (CSI).
            </p>
        </div>
        """)

    st.divider()

    st.markdown("### Suggested Meeting Discussion")

    st.info("""
    I developed this preliminary prototype to better understand
    RIS-assisted MIMO optimization and explore how AI could
    contribute to RIS phase configuration.

    I would appreciate your guidance on improving the channel
    model and learning methodology for further research.
    """)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.html("""
<div style="
    text-align:center;
    color:#8da9c2;
    padding:12px;
    font-size:12px;
">
    <b>RIS-Assisted MIMO Research Prototype</b><br>
    Preliminary Simulation • Wireless Communications • AI Research
</div>
""")
