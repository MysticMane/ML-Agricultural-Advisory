import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import json
from pathlib import Path

# ===========================
# 🔴 CHANGE ONLY THIS
# ===========================
IMAGE_PATH = r"E:\Major Project LY\MIL_SANITY_PROJECT\data\cuc.jpg"

# ===========================
# PATHS
# ===========================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_ROOT / "models" / "efficientnetv2_multilabel_full.pth"

# ===========================
# CONFIG
# ===========================
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONF_THRESH = 0.30
CONF_SAT = 0.70
TOP_K_PLANTS = 2   # 👈 THIS IS THE FIX

# ===========================
# LOAD MODEL
# ===========================
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
class_names = ckpt["class_names"]

model = models.efficientnet_v2_s(weights=None)
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(class_names)
)
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE)
model.eval()

# ===========================
# TRANSFORM
# ===========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ===========================
# FIXED CROPS
# ===========================
def fixed_crops(img, size=224):
    w, h = img.size
    crops = []

    crops.append(img.resize((size, size)))

    half = min(w, h) // 4
    cx, cy = w // 2, h // 2

    crops.append(img.crop((cx-half, cy-half, cx+half, cy+half)).resize((size, size)))
    crops.append(img.crop((0, 0, half*2, half*2)).resize((size, size)))
    crops.append(img.crop((w-half*2, 0, w, half*2)).resize((size, size)))
    crops.append(img.crop((0, h-half*2, half*2, h)).resize((size, size)))
    crops.append(img.crop((w-half*2, h-half*2, w, h)).resize((size, size)))

    return crops

# ===========================
# DPI → AGRONOMIC SEVERITY
# ===========================
def agronomic_severity(dpi, gamma=0.6):
    return round(100 * (dpi ** 0.5) * gamma, 2)

# ===========================
# INFERENCE
# ===========================
def infer_single_image(image_path):
    img = Image.open(image_path).convert("RGB")

    # ---------- FULL IMAGE PASS ----------
    with torch.no_grad():
        x = transform(img).unsqueeze(0).to(DEVICE)
        probs = torch.sigmoid(model(x))[0].cpu().numpy()

    # ---------- PLANT SCORING ----------
    plant_scores = {}
    for cls, p in zip(class_names, probs):
        plant = cls.split("_")[0]
        plant_scores[plant] = plant_scores.get(plant, 0) + p

    top_plants = sorted(
        plant_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:TOP_K_PLANTS]

    crops = fixed_crops(img)

    final_output = {}

    # ---------- PER-PLANT DISEASE + DPI ----------
    with torch.no_grad():
        for plant, plant_score in top_plants:
            per_class_vals = {
                c: [] for c in class_names if c.startswith(plant)
            }

            for crop in crops:
                x = transform(crop).unsqueeze(0).to(DEVICE)
                crop_probs = torch.sigmoid(model(x))[0].cpu().numpy()

                for cls, p in zip(class_names, crop_probs):
                    if cls.startswith(plant) and p >= CONF_THRESH:
                        per_class_vals[cls].append(float(p))

            diseases = {}
            for cls, vals in per_class_vals.items():
                if not vals:
                    continue

                dpi = sum(min(1.0, p / CONF_SAT) for p in vals) / len(crops)

                diseases[cls] = {
                    "confidence": round(float(np.median(vals)), 4),
                    "disease_pressure_index": round(float(dpi), 4),
                    "severity_percent": agronomic_severity(dpi)
                }

            if diseases:
                final_output[plant] = {
                    "plant_confidence": round(float(plant_score), 4),
                    "diseases": diseases
                }

    print("\n🖼️ Image:", image_path)
    print(json.dumps(final_output, indent=2))


# ===========================
# RUN
# ===========================
if __name__ == "__main__":
    infer_single_image(IMAGE_PATH)
