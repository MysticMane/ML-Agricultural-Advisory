import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    classification_report
)
import pandas as pd
from tqdm import tqdm

# ================= PATHS =================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

TEST_DIR = PROJECT_ROOT / "data" / "test"
MODEL_PATH = PROJECT_ROOT / "models" / "efficientnetv2_multilabel_full.pth"

# ================= CONFIG =================
IMG_SIZE = 224
BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.5

# ================= DATASET =================
class MultiLabelTestDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.classes = sorted(d.name for d in root.iterdir() if d.is_dir())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []

        for cls in self.classes:
            for img in (root / cls).iterdir():
                if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    label = torch.zeros(len(self.classes))
                    label[self.class_to_idx[cls]] = 1.0
                    self.samples.append((img, label))

        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), label

# ================= LOAD DATA =================
dataset = MultiLabelTestDataset(TEST_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"🔍 Evaluating on {len(dataset)} images")
print(f"🧪 Classes: {len(dataset.classes)}")

# ================= LOAD MODEL =================
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

model = models.efficientnet_v2_s(weights=None)
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(dataset.classes)
)
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE)
model.eval()

# ================= INFERENCE =================
all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in tqdm(loader, desc="Running inference"):
        imgs = imgs.to(DEVICE)
        labels = labels.cpu().numpy()

        logits = model(imgs)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= THRESHOLD).astype(int)

        all_preds.append(preds)
        all_labels.append(labels)

y_pred = np.vstack(all_preds)
y_true = np.vstack(all_labels)

# ================= METRICS =================
subset_acc = accuracy_score(y_true, y_pred)
precision_micro = precision_score(y_true, y_pred, average="micro", zero_division=0)
precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
recall_micro = recall_score(y_true, y_pred, average="micro", zero_division=0)
recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
f1_micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
hamming = hamming_loss(y_true, y_pred)

# ================= PRINT RESULTS =================
print("\n📊 OVERALL PERFORMANCE")
print(f"Subset Accuracy : {subset_acc:.4f}")
print(f"Precision (Micro): {precision_micro:.4f}")
print(f"Precision (Macro): {precision_macro:.4f}")
print(f"Recall (Micro)   : {recall_micro:.4f}")
print(f"Recall (Macro)   : {recall_macro:.4f}")
print(f"F1-score (Micro) : {f1_micro:.4f}")
print(f"F1-score (Macro) : {f1_macro:.4f}")
print(f"Hamming Loss    : {hamming:.4f}")

# ================= PER-CLASS REPORT =================
report = classification_report(
    y_true,
    y_pred,
    target_names=dataset.classes,
    zero_division=0,
    output_dict=True
)

df_report = pd.DataFrame(report).transpose()
csv_path = PROJECT_ROOT / "models" / "disease_classification_report.csv"
df_report.to_csv(csv_path)

print("\n📁 Per-class classification report saved to:")
print(csv_path)

print("\n📄 SAMPLE PER-CLASS METRICS")
print(df_report.head())
