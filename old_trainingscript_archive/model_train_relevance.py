import cv2
import random
import shutil
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

IMG_SIZE = 96
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-3
SEED = 42

TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Root directory that contains "relevant"/"irrelevant" folders.
DATA_ROOT = Path(".")
# Output folder for preprocessed train/val/test splits.
PROCESSED_ROOT = Path("processed_data")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Load, resize, and normalize a single image.
def preprocess_image(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    img = img.astype(np.float32) / 255.0
    return img


# Discover labeled images under DATA_ROOT.
def find_images():
    images = []
    labels = []

    for path in DATA_ROOT.rglob("*"):
        if path.is_dir() and path.name.lower() in ["relevant", "irrelevant"]:
            label = 1 if path.name.lower() == "relevant" else 0
            for img_file in path.glob("*.*"):
                if img_file.suffix.lower() in [".jpg", ".png", ".jpeg"]:
                    images.append(img_file)
                    labels.append(label)

    return images, labels


# Save preprocessed images into a split directory.
def save_processed_split(paths, labels, split_name):
    for cls in ["relevant", "irrelevant"]:
        (PROCESSED_ROOT / split_name / cls).mkdir(parents=True, exist_ok=True)

    for img_path, label in tqdm(zip(paths, labels), total=len(paths)):
        img = preprocess_image(img_path)
        if img is None:
            continue

        cls_name = "relevant" if label == 1 else "irrelevant"
        out_name = img_path.name
        out_path = PROCESSED_ROOT / split_name / cls_name / out_name

        cv2.imwrite(str(out_path), (img * 255).astype(np.uint8)[:, :, ::-1])


class LightDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        for label, cls in enumerate(["irrelevant", "relevant"]):
            for img in (root / cls).glob("*"):
                self.samples.append((img, label))

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5] * 3, std=[0.25] * 3),
            ]
        )

    # Dataset size.
    def __len__(self):
        return len(self.samples)

    # Load one image + label.
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 1),
        )

    # Forward pass to a single relevance score.
    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze()


# Run one train/eval epoch and return loss/accuracy.
def run_epoch(model, loader, optimizer=None):
    train = optimizer is not None
    losses, preds, targets = [], [], []

    model.train() if train else model.eval()

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        out = model(x)
        loss = nn.BCELoss()(out, y)

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        losses.append(loss.item())
        preds.extend((out > 0.5).cpu().numpy())
        targets.extend(y.cpu().numpy())

    return np.mean(losses), accuracy_score(targets, preds)


# CLI entry point for training the relevance classifier.
def main():
    print("🔍 Searching for data...")
    images, labels = find_images()
    print(f"Found {len(images)} images")

    X_temp, X_test, y_temp, y_test = train_test_split(
        images, labels, test_size=TEST_SPLIT, stratify=labels, random_state=SEED
    )

    val_ratio = VAL_SPLIT / (TRAIN_SPLIT + VAL_SPLIT)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=SEED
    )

    if PROCESSED_ROOT.exists():
        shutil.rmtree(PROCESSED_ROOT)

    print("🧹 Preprocessing & saving images...")
    save_processed_split(X_train, y_train, "train")
    save_processed_split(X_val, y_val, "val")
    save_processed_split(X_test, y_test, "test")

    train_ds = LightDataset(PROCESSED_ROOT / "train")
    val_ds = LightDataset(PROCESSED_ROOT / "val")
    test_ds = LightDataset(PROCESSED_ROOT / "test")

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, BATCH_SIZE)
    test_loader = DataLoader(test_ds, BATCH_SIZE)

    model = TinyCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_accs, val_accs = [], []
    train_losses, val_losses = [], []

    print("🧠 Training...")
    for epoch in range(EPOCHS):
        tl, ta = run_epoch(model, train_loader, optimizer)
        vl, va = run_epoch(model, val_loader)

        train_losses.append(tl)
        val_losses.append(vl)
        train_accs.append(ta)
        val_accs.append(va)

        print(f"Epoch {epoch+1:02d} | " f"Train Acc {ta:.3f} | Val Acc {va:.3f}")

    print("🧪 Testing...")
    test_loss, test_acc = run_epoch(model, test_loader)
    print(f"Test Accuracy: {test_acc:.3f}")

    torch.save(model.state_dict(), "light_relevance_cnn.pth")

    print("📈 Plotting results...")
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="val")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="train")
    plt.plot(val_accs, label="val")
    plt.title("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_results.png")
    plt.show()


if __name__ == "__main__":
    main()
