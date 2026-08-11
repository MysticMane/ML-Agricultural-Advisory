import shutil
from pathlib import Path

# ========= PATH RESOLUTION =========
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

RAW_ROOT = PROJECT_ROOT.parent / "Data" / "RAW_DATASET"

SRC_TRAIN = RAW_ROOT / "train"
SRC_TEST  = RAW_ROOT / "test"

DST_TRAIN = PROJECT_ROOT / "data" / "train"
DST_TEST  = PROJECT_ROOT / "data" / "test"
# ==================================

def copy_dir(src: Path, dst: Path):
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")

    if dst.exists():
        print(f"⚠️ Skipping (already exists): {dst}")
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    print(f"✅ Copied: {src} → {dst}")

def main():
    print("📂 Copying RAW dataset...\n")
    copy_dir(SRC_TRAIN, DST_TRAIN)
    copy_dir(SRC_TEST, DST_TEST)
    print("\n✅ Dataset copy completed.")

if __name__ == "__main__":
    main()
