
import numpy as np
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report

print("=" * 60)
print("AI-BASED RIS PHASE CLASSIFICATION")
print("=" * 60)

# 1. LOAD DATASET
df = pd.read_csv("dataset/ris_training_data.csv")

X = df.iloc[:, 0:72].values
phases = df.iloc[:, 72:80].values

# 2. CONVERT PHASES INTO CLASS LABELS
# 8 possible phase shifts: 0, 45, 90, ..., 315 degrees

phase_values = np.arange(8) * (2 * np.pi / 8)

y = np.argmin(
    np.abs(
        np.angle(
            np.exp(1j * (phases[:, :, None] - phase_values))
        )
    ),
    axis=2
)

print("Input shape:", X.shape)
print("Target shape:", y.shape)
print("Available classes:", np.unique(y))

# 3. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 4. FEATURE SCALING
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. BASE NEURAL NETWORK
base_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.01,
    max_iter=1500,
    early_stopping=True,
    validation_fraction=0.15,
    random_state=42
)

# 6. MULTI-OUTPUT CLASSIFIER
# Each RIS element gets its own 8-class classifier.

model = MultiOutputClassifier(
    base_model,
    n_jobs=1
)

print("\nTraining 8 independent neural network classifiers...")

model.fit(X_train_scaled, y_train)

print("Training completed successfully!")

# 7. PHASE PREDICTION
predictions = model.predict(X_test_scaled)

# 8. CLASSIFICATION ACCURACY
accuracy = accuracy_score(
    y_test.reshape(-1),
    predictions.reshape(-1)
)

element_accuracy = np.mean(
    y_test == predictions,
    axis=0
)

# 9. CIRCULAR PHASE ERROR
phase_error = np.angle(
    np.exp(
        1j * (predictions - y_test) * (2 * np.pi / 8)
    )
)

mae = np.mean(np.abs(phase_error))

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(
    "Overall Phase Classification Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print(
    "Circular Phase MAE:",
    round(mae, 4),
    "radians"
)

print(
    "Circular Phase MAE:",
    round(np.degrees(mae), 2),
    "degrees"
)

print("\nPER-ELEMENT ACCURACY")

for i, score in enumerate(element_accuracy):
    print(f"RIS Element {i + 1}: {score * 100:.2f}%")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test.reshape(-1),
        predictions.reshape(-1),
        zero_division=0
    )
)

# 10. SAVE MODEL AND SCALER
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/ris_ai_model.pkl"
)

joblib.dump(
    scaler,
    "models/ris_scaler.pkl"
)

print("\nModel saved: models/ris_ai_model.pkl")
print("Scaler saved: models/ris_scaler.pkl")

print("\nCLASSIFICATION TRAINING COMPLETED!")
print("=" * 60)
