import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pathlib import Path
from tqdm import tqdm

# ==============================
# PATHS (EDIT ONLY THESE)
# ==============================
MODEL_PATH = r"E:\Major Project LY\MIL_FULL_PROJECT\models\efficientnetv2_multilabel_full.pth"
TEST_DIR = r"E:\Major Project LY\MIL_FULL_PROJECT\data\test"
OUTPUT = "plant_confusion_matrix.png"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
THRESH = 0.3

# ==============================
# TRANSFORM
# ==============================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=16, shuffle=False)

class_names = dataset.classes
num_classes = len(class_names)

# ------------------------------
# Extract plant names
# ------------------------------
def get_plant(label):
    return label.split("_")[0]

plant_list = sorted(list(set(get_plant(c) for c in class_names)))
plant_to_idx = {p:i for i,p in enumerate(plant_list)}

print("Plants:", plant_list)

# ==============================
# LOAD MODEL
# ==============================
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

model = models.efficientnet_v2_s(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE)
model.eval()

# ==============================
# PREDICTIONS
# ==============================
true_plants = []
pred_plants = []

with torch.no_grad():
    for imgs, labels in tqdm(loader):
        imgs = imgs.to(DEVICE)
        outputs = torch.sigmoid(model(imgs)).cpu().numpy()

        for i in range(len(labels)):

            # TRUE plant
            true_label = class_names[labels[i]]
            true_plant = get_plant(true_label)
            true_plants.append(plant_to_idx[true_plant])

            # PREDICT plant = highest probability disease
            pred_idx = outputs[i].argmax()
            pred_label = class_names[pred_idx]
            pred_plant = get_plant(pred_label)
            pred_plants.append(plant_to_idx[pred_plant])

# ==============================
# CONFUSION MATRIX
# ==============================
cm = confusion_matrix(true_plants, pred_plants)

plt.figure(figsize=(9,7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=plant_list,
            yticklabels=plant_list)

plt.xlabel("Predicted Plant")
plt.ylabel("Actual Plant")
plt.title("Plant-wise Confusion Matrix")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT, dpi=300)

print("\nSaved:", OUTPUT)
