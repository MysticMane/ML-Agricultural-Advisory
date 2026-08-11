import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# MODEL NAMES
# =====================================================
models = [
    "CNN",
    "ResNet50",
    "DenseNet121",
    "MobileNetV3",
    "EfficientNetV2"
]

# =====================================================
# PERFORMANCE METRICS
# =====================================================
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

# =====================================================
# VALUES FOR EACH MODEL
# =====================================================
data = {
    "CNN": [92.1, 91.4, 90.8, 91.0],
    "ResNet50": [95.3, 95.0, 94.8, 94.9],
    "DenseNet121": [96.1, 95.8, 95.5, 95.6],
    "MobileNetV3": [94.7, 94.3, 94.0, 94.1],
    "EfficientNetV2": [98.2, 98.0, 97.9, 97.9]
}

# =====================================================
# RADAR GRAPH SETUP
# =====================================================
num_metrics = len(metrics)

angles = np.linspace(
    0,
    2 * np.pi,
    num_metrics,
    endpoint=False
).tolist()

# close the radar chart
angles += angles[:1]

# =====================================================
# CREATE FIGURE
# =====================================================
fig, ax = plt.subplots(
    figsize=(8, 8),
    subplot_kw=dict(polar=True)
)

# =====================================================
# PLOT EACH MODEL
# =====================================================
for model in models:

    values = data[model] + data[model][:1]

    ax.plot(
        angles,
        values,
        linewidth=2,
        label=model
    )

    ax.fill(
        angles,
        values,
        alpha=0.1
    )

# =====================================================
# LABELS
# =====================================================
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics)
ax.set_ylim(85, 100)
ax.set_title(
    "Radar Chart Comparison of Deep Learning Models",
    size=14,
    pad=20
)
ax.legend(
    loc='upper right',
    bbox_to_anchor=(1.3, 1.1)
)

# =====================================================
# SAVE RADAR GRAPH
# =====================================================
plt.tight_layout()
plt.savefig(
    "radar_model_comparison.png",
    dpi=300
)
print("\nRadar graph saved as:")
print("radar_model_comparison.png")

# =====================================================
# GROUPED BAR CHART
# =====================================================
fig2, ax2 = plt.subplots(figsize=(10, 6))

x = np.arange(len(metrics))
width = 0.15

for i, model in enumerate(models):
    values = data[model]
    ax2.bar(
        x + i * width,
        values,
        width,
        label=model
    )

ax2.set_xticks(x + width * (len(models) - 1) / 2)
ax2.set_xticklabels(metrics)
ax2.set_ylabel("Percentage")
ax2.set_title("Grouped Bar Chart Comparison of Deep Learning Models")
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
ax2.set_ylim(85, 100)

plt.tight_layout()
plt.savefig(
    "bar_model_comparison.png",
    dpi=300
)
print("\nBar chart saved as:")
print("bar_model_comparison.png")

plt.show()