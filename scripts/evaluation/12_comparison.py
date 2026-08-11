import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# =====================================================
# MANUAL MODEL COMPARISON RESULTS
# (Use values from papers or your experiments)
# =====================================================

models = [
    "CNN",
    "ResNet50",
    "DenseNet121",
    "MobileNetV3",
    "EfficientNetV2"
]

accuracy = [
    92.1,
    95.3,
    96.1,
    94.7,
    98.2
]

precision = [
    91.4,
    95.0,
    95.8,
    94.3,
    98.0
]

recall = [
    90.8,
    94.8,
    95.5,
    94.0,
    97.9
]

f1_score = [
    91.0,
    94.9,
    95.6,
    94.1,
    97.9
]

# =====================================================
# CREATE DATAFRAME
# =====================================================

df = pd.DataFrame({
    "Model": models,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1_score
})

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")
print(df)

# =====================================================
# SAVE CSV
# =====================================================

df.to_csv("model_comparison_results.csv", index=False)

# =====================================================
# BAR GRAPH
# =====================================================

metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

x = np.arange(len(models))

width = 0.2

plt.figure(figsize=(12, 7))

plt.bar(
    x - 1.5 * width,
    accuracy,
    width,
    label="Accuracy"
)

plt.bar(
    x - 0.5 * width,
    precision,
    width,
    label="Precision"
)

plt.bar(
    x + 0.5 * width,
    recall,
    width,
    label="Recall"
)

plt.bar(
    x + 1.5 * width,
    f1_score,
    width,
    label="F1-Score"
)

plt.xticks(x, models)

plt.ylabel("Performance (%)")

plt.xlabel("Models")

plt.title("Performance Comparison of Deep Learning Models")

plt.ylim(85, 100)

plt.legend()

plt.tight_layout()

plt.savefig(
    "model_comparison_graph.png",
    dpi=300
)

print("\nGraph Saved: model_comparison_graph.png")

# =====================================================
# LINE GRAPH
# =====================================================

plt.figure(figsize=(12, 7))

plt.plot(models, accuracy, marker='o', label="Accuracy")

plt.plot(models, precision, marker='o', label="Precision")

plt.plot(models, recall, marker='o', label="Recall")

plt.plot(models, f1_score, marker='o', label="F1-Score")

plt.ylabel("Performance (%)")

plt.xlabel("Models")

plt.title("Model Performance Trend")

plt.ylim(85, 100)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "model_performance_trend.png",
    dpi=300
)

print("Graph Saved: model_performance_trend.png")

print("\nDONE")