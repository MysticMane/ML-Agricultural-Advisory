import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import f_oneway
from tqdm import tqdm
import os

# =====================================================
# PATHS
# =====================================================
MODEL_PATH = r"D:\College Projects\Major Project LY\MIL_FULL_PROJECT\models\efficientnetv2_multilabel_full.pth"

TEST_DIR = r"D:\College Projects\Major Project LY\MIL_FULL_PROJECT\data\test"

OUTPUT_SUMMARY = "plant_anova_summary.csv"
OUTPUT_STATS = "plant_anova_statistics.csv"

GRAPH1 = "plant_mean_confidence.png"
GRAPH2 = "plant_confidence_boxplot.png"

# =====================================================
# SETTINGS
# =====================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 224
BATCH_SIZE = 16

# =====================================================
# CHECK PATHS
# =====================================================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"\nModel not found:\n{MODEL_PATH}")

if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(f"\nTest directory not found:\n{TEST_DIR}")

# =====================================================
# TRANSFORM
# =====================================================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =====================================================
# LOAD DATASET
# =====================================================
dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = dataset.classes
num_classes = len(class_names)

print("\n==============================")
print("DATASET LOADED")
print("==============================")
print("Total Classes:", num_classes)

# =====================================================
# EXTRACT PLANT NAMES
# =====================================================
def get_plant_name(label):

    return label.split("_")[0]

plant_names = sorted(
    list(set(get_plant_name(c) for c in class_names))
)

print("\nPlants Found:")
for p in plant_names:
    print("-", p)

# =====================================================
# LOAD MODEL
# =====================================================
print("\n==============================")
print("LOADING MODEL")
print("==============================")

ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

model = models.efficientnet_v2_s(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model.load_state_dict(ckpt["model_state"])

model.to(DEVICE)
model.eval()

print("Model Loaded Successfully")
print("Running on:", DEVICE)

# =====================================================
# STORE PLANT-WISE CONFIDENCES
# =====================================================
plant_confidences = {
    plant: [] for plant in plant_names
}

# =====================================================
# INFERENCE
# =====================================================
print("\n==============================")
print("RUNNING INFERENCE")
print("==============================")

with torch.no_grad():

    for imgs, labels in tqdm(loader):

        imgs = imgs.to(DEVICE)

        outputs = torch.sigmoid(model(imgs))

        outputs = outputs.cpu().numpy()

        for i in range(len(labels)):

            true_idx = labels[i].item()

            true_class = class_names[true_idx]

            true_plant = get_plant_name(true_class)

            # highest predicted probability
            confidence = np.max(outputs[i])

            plant_confidences[true_plant].append(confidence)

# =====================================================
# PLANT-WISE STATISTICS
# =====================================================
print("\n==============================")
print("PLANT-WISE STATISTICS")
print("==============================")

anova_groups = []

stats_data = []

for plant in plant_names:

    scores = plant_confidences[plant]

    mean_score = np.mean(scores)
    std_score = np.std(scores)
    min_score = np.min(scores)
    max_score = np.max(scores)

    print(f"{plant:20s} | Mean = {mean_score:.4f}")

    anova_groups.append(scores)

    stats_data.append({
        "Plant": plant,
        "Mean": mean_score,
        "Std": std_score,
        "Min": min_score,
        "Max": max_score,
        "Samples": len(scores)
    })

# =====================================================
# ANOVA TEST
# =====================================================
print("\n==============================")
print("PLANT-WISE ANOVA TEST")
print("==============================")

f_stat, p_value = f_oneway(*anova_groups)

print(f"F-Statistic : {f_stat:.6f}")
print(f"P-Value     : {p_value:.10f}")

# =====================================================
# INTERPRETATION
# =====================================================
alpha = 0.05

if p_value < alpha:

    interpretation = (
        "Statistically Significant Difference Exists Between Plants"
    )

else:

    interpretation = (
        "No Statistically Significant Difference Between Plants"
    )

print("\nInterpretation:")
print(interpretation)

# =====================================================
# SAVE CSV FILES
# =====================================================
summary_df = pd.DataFrame([{
    "F_Statistic": f_stat,
    "P_Value": p_value,
    "Interpretation": interpretation
}])

stats_df = pd.DataFrame(stats_data)

summary_df.to_csv(OUTPUT_SUMMARY, index=False)
stats_df.to_csv(OUTPUT_STATS, index=False)

# =====================================================
# GRAPH 1
# MEAN CONFIDENCE BAR GRAPH
# =====================================================
plt.figure(figsize=(10, 6))

plt.bar(
    stats_df["Plant"],
    stats_df["Mean"]
)

plt.ylabel("Mean Confidence")

plt.xlabel("Plant Type")

plt.title("Plant-wise Mean Confidence Scores")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(GRAPH1, dpi=300)

print("\nSaved:", GRAPH1)

# =====================================================
# GRAPH 2
# BOXPLOT DISTRIBUTION
# =====================================================
plt.figure(figsize=(12, 7))

boxplot_data = []

for plant in plant_names:
    boxplot_data.append(
        plant_confidences[plant]
    )

plt.boxplot(
    boxplot_data,
    labels=plant_names,
    showfliers=False
)

plt.ylabel("Confidence Scores")

plt.xlabel("Plant Type")

plt.title("Plant-wise Confidence Distribution")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(GRAPH2, dpi=300)

print("Saved:", GRAPH2)

# =====================================================
# FINAL OUTPUT
# =====================================================
print("\n==============================")
print("FILES GENERATED")
print("==============================")

print("1.", OUTPUT_SUMMARY)
print("2.", OUTPUT_STATS)
print("3.", GRAPH1)
print("4.", GRAPH2)

print("\nDONE")