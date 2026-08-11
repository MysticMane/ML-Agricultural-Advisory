import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ================= CONFIG =================
DATA_DIR = "data/plant/val"  # use your validation set
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

class_names = dataset.classes
num_classes = len(class_names)

# ================= LOAD MODELS =================

def load_resnet():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)

def load_mobilenet():
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model.to(DEVICE)

def load_your_model():
    model = models.efficientnet_v2_s(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    
    ckpt = torch.load("models/disease_classification_report.pth", map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    
    return model.to(DEVICE)

models_dict = {
    "ResNet18": load_resnet(),
    "MobileNetV2": load_mobilenet(),
    "Your_Model": load_your_model()
}

# ================= EVALUATION =================

def evaluate(model):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    return np.array(y_true), np.array(y_pred)

results = {}

for name, model in models_dict.items():
    print(f"\nEvaluating {name}...")
    y_true, y_pred = evaluate(model)

    report = classification_report(y_true, y_pred, output_dict=True)
    
    results[name] = {
        "accuracy": report["accuracy"],
        "precision": report["weighted avg"]["precision"],
        "recall": report["weighted avg"]["recall"],
        "f1": report["weighted avg"]["f1-score"],
        "confusion": confusion_matrix(y_true, y_pred)
    }

# ================= PLOTTING =================

metrics = ["accuracy", "precision", "recall", "f1"]

for metric in metrics:
    values = [results[m][metric] for m in models_dict]

    plt.figure()
    plt.bar(models_dict.keys(), values)
    plt.title(f"{metric.upper()} Comparison")
    plt.ylabel(metric)
    plt.savefig(f"{metric}_comparison.png")

# ================= CONFUSION MATRIX =================

for name in models_dict:
    plt.figure(figsize=(8,6))
    sns.heatmap(results[name]["confusion"], annot=False, cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{name}_confusion.png")

print("\n✅ Comparison graphs saved!")