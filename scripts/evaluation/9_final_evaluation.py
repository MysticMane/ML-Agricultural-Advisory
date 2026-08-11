import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from pathlib import Path
from tqdm import tqdm

# =============================
# PATHS (EDIT)
# =============================
MODEL_PATH = r"E:\Major Project LY\MIL_FULL_PROJECT\models\efficientnetv2_multilabel_full.pth"
TEST_DIR   = r"E:\Major Project LY\MIL_FULL_PROJECT\data\test"
OUT_DIR    = "plant_level_results"
Path(OUT_DIR).mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224

# =============================
# TRANSFORM
# =============================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=16, shuffle=False)

class_names = dataset.classes

# -------- plant extraction --------
def plant(name):
    return name.split("_")[0]

plants = sorted(list(set(plant(c) for c in class_names)))
plant_to_idx = {p:i for i,p in enumerate(plants)}
print("Plants:", plants)

num_classes = len(class_names)
num_plants = len(plants)

# =============================
# LOAD MODEL
# =============================
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

model = models.efficientnet_v2_s(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE)
model.eval()

# =============================
# PREDICT
# =============================
y_true = []
y_score = []

with torch.no_grad():
    for imgs, labels in tqdm(loader):
        imgs = imgs.to(DEVICE)
        probs = torch.sigmoid(model(imgs)).cpu().numpy()

        for i in range(len(labels)):

            # TRUE PLANT
            true_plant = plant(class_names[labels[i]])
            true_idx = plant_to_idx[true_plant]

            # aggregate disease probabilities → plant probability
            plant_probs = np.zeros(num_plants)
            for d_idx, p in enumerate(probs[i]):
                p_name = plant(class_names[d_idx])
                plant_probs[plant_to_idx[p_name]] = max(
                    plant_probs[plant_to_idx[p_name]], p
                )

            y_true.append(true_idx)
            y_score.append(plant_probs)

y_true = np.array(y_true)
y_score = np.array(y_score)
y_pred = np.argmax(y_score, axis=1)

# =============================
# 1️⃣ CONFUSION MATRIX
# =============================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=plants, yticklabels=plants)
plt.xlabel("Predicted Plant")
plt.ylabel("Actual Plant")
plt.title("Plant-wise Confusion Matrix")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=300)
plt.close()

print("Saved confusion matrix")

# =============================
# 2️⃣ ROC CURVES
# =============================
plt.figure(figsize=(7,6))

for i,pname in enumerate(plants):
    true_bin = (y_true == i).astype(int)
    fpr,tpr,_ = roc_curve(true_bin, y_score[:,i])
    roc_auc = auc(fpr,tpr)
    plt.plot(fpr,tpr,label=f"{pname} (AUC={roc_auc:.2f})")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Plant-wise ROC Curves")
plt.legend(fontsize=7)
plt.savefig(f"{OUT_DIR}/roc_curves.png", dpi=300)
plt.close()

print("Saved ROC")

# =============================
# 3️⃣ PRECISION-RECALL
# =============================
plt.figure(figsize=(7,6))

for i,pname in enumerate(plants):
    true_bin = (y_true == i).astype(int)
    precision,recall,_ = precision_recall_curve(true_bin, y_score[:,i])
    plt.plot(recall,precision,label=pname)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Plant-wise Precision-Recall Curves")
plt.legend(fontsize=7)
plt.savefig(f"{OUT_DIR}/pr_curves.png", dpi=300)
plt.close()

print("Saved PR curves")

# =============================
# 4️⃣ CLASS DISTRIBUTION
# =============================
counts = np.bincount(y_true)
plt.figure(figsize=(10,4))
plt.bar(plants,counts)
plt.xticks(rotation=45)
plt.title("Plant Distribution in Test Set")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/plant_distribution.png", dpi=300)
plt.close()

print("Saved distribution")

# =============================
# 5️⃣ CONFIDENCE HISTOGRAM
# =============================
plt.figure(figsize=(6,4))
plt.hist(y_score.flatten(), bins=50)
plt.xlabel("Confidence")
plt.ylabel("Frequency")
plt.title("Prediction Confidence Distribution")
plt.savefig(f"{OUT_DIR}/confidence_histogram.png", dpi=300)
plt.close()

print("\nAll plant-level evaluation graphs saved in:", OUT_DIR)
