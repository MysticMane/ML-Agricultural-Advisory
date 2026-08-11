from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

# ========= PATH RESOLUTION =========
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DATA_ROOT = PROJECT_ROOT / "data" / "train"
MODEL_PATH = PROJECT_ROOT / "models" / "efficientnetv2_multilabel_full.pth"
# ==================================

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class MultiLabelFolderDataset(Dataset):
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
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
            transforms.RandomGrayscale(p=0.1),
            transforms.GaussianBlur(3),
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

dataset = MultiLabelFolderDataset(DATA_ROOT)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

print(f"Classes: {len(dataset.classes)}")
print(f"Images : {len(dataset)}")
print(f"Device : {DEVICE}")

model = models.efficientnet_v2_s(
    weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
)
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(dataset.classes)
)
model.to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

model.train()
for epoch in range(EPOCHS):
    total_loss = 0.0
    loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for imgs, labels in loop:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    print(f"Epoch {epoch+1} | Avg Loss: {total_loss / len(loader):.4f}")

MODEL_PATH.parent.mkdir(exist_ok=True)
torch.save(
    {"model_state": model.state_dict(), "class_names": dataset.classes},
    MODEL_PATH
)

print(f"\n✅ Training complete. Model saved to:\n{MODEL_PATH}")
