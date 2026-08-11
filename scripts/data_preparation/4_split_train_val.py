import random
import shutil
from pathlib import Path

# ================= CONFIG =================
VAL_RATIO = 0.2
SEED = 42

# ================= PATH RESOLUTION =================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

TRAIN_DIR = PROJECT_ROOT / "data" / "train"
VAL_DIR   = PROJECT_ROOT / "data" / "val"

# ========================================
def main():
    random.seed(SEED)

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Train folder not found: {TRAIN_DIR}")

    if VAL_DIR.exists():
        print("⚠️ data/val already exists. Aborting to avoid overwrite.")
        return

    print("📂 Creating validation split (80/20)...\n")
    VAL_DIR.mkdir(parents=True)

    for class_dir in TRAIN_DIR.iterdir():
        if not class_dir.is_dir():
            continue

        images = [
            img for img in class_dir.iterdir()
            if img.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        if len(images) < 5:
            print(f"⚠️ Skipping {class_dir.name} (too few images)")
            continue

        random.shuffle(images)
        val_count = int(len(images) * VAL_RATIO)

        val_class_dir = VAL_DIR / class_dir.name
        val_class_dir.mkdir(parents=True, exist_ok=True)

        for img in images[:val_count]:
            shutil.move(str(img), str(val_class_dir / img.name))

        print(
            f"✔ {class_dir.name}: "
            f"{val_count} → val, {len(images) - val_count} → train"
        )

    print("\n✅ Train/Val split completed successfully.")

if __name__ == "__main__":
    main()
