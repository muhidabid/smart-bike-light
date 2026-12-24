import os
import glob
import copy
import json
import csv
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from collections import deque
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torch.nn.functional as F

Image.MAX_IMAGE_PIXELS = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Cluster paths for day/twilight/night datasets; update manually for your environment.
DAY_DIR = "/home/vault/v123be/v123be23/data/day"
TWILIGHT_DIR = "/home/vault/v123be/v123be23/data/twilight"
NIGHT_DIR = "/home/vault/v123be/v123be23/data/night"

CLASS_NAMES = {0: "day", 1: "twilight", 2: "night"}
CLASS_DIRS = {0: DAY_DIR, 1: TWILIGHT_DIR, 2: NIGHT_DIR}
REPORT_CSV = os.environ.get("CNN_TRAIN_REPORT_CSV", "output/training_report_cnn.csv")


class LightingDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    # Dataset size.
    def __len__(self):
        return len(self.df)

    # Load one image + label.
    def __getitem__(self, idx):
        filepath = self.df.iloc[idx]["filepath"]
        label = int(self.df.iloc[idx]["label"])
        image = Image.open(filepath).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# Recursively collect image files under a base directory.
def get_image_files_recursive(base_dir):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    files = []
    for root, _, filenames in os.walk(base_dir):
        for f in filenames:
            if f.lower().endswith(exts):
                files.append(os.path.join(root, f))
    return files


# Count layer types for model size reporting.
def count_model_layers(model: nn.Module) -> dict:
    counts = {
        "conv2d": 0,
        "linear": 0,
        "batchnorm2d": 0,
        "relu": 0,
        "maxpool2d": 0,
    }
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            counts["conv2d"] += 1
        elif isinstance(m, nn.Linear):
            counts["linear"] += 1
        elif isinstance(m, nn.BatchNorm2d):
            counts["batchnorm2d"] += 1
        elif isinstance(m, nn.ReLU):
            counts["relu"] += 1
        elif isinstance(m, nn.MaxPool2d):
            counts["maxpool2d"] += 1
    counts["total_listed_layers"] = sum(counts.values())
    return counts


# Append a row to the training report CSV.
def append_training_report_csv(
    csv_path: str,
    row: dict,
    fieldnames: List[str],
) -> None:
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# Build a dataframe of all images with class labels.
def build_labeled_dataframe():
    rows = []
    for label_id, root in CLASS_DIRS.items():
        if not os.path.isdir(root):
            raise ValueError(f"Required directory not found: {root}")
        files = get_image_files_recursive(root)
        for fpath in files:
            rows.append(
                {
                    "filepath": fpath,
                    "filename": os.path.basename(fpath),
                    "label": label_id,
                    "class_name": CLASS_NAMES[label_id],
                }
            )
    if not rows:
        raise ValueError("No images found in any of the class directories.")
    df = pd.DataFrame(rows)
    print("Images per class:")
    print(df["class_name"].value_counts())
    return df


class LightingCNN(nn.Module):
    """
    Small CNN + global average pooling.
    width controls size:
      width=32  -> very light
      width=48  -> medium
      width=64  -> stronger (still far smaller than ResNet18)
    """

    def __init__(self, num_classes=3, width=48, dropout_rate=0.25):
        super().__init__()

        def block(in_ch, out_ch, stride):
            return nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, width, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            block(width, width * 2, stride=2),
            block(width * 2, width * 4, stride=2),
            block(width * 4, width * 4, stride=2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(width * 4, num_classes),
        )

    # Forward pass to logits.
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    # Return True when patience is exceeded.
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class MovingAverage:
    def __init__(self, window_size=5):
        self.values = deque(maxlen=window_size)

    # Update the moving average with a new value.
    def update(self, value):
        self.values.append(value)
        return sum(self.values) / len(self.values)


# Train the CNN with smoothing and early stopping.
def train_model_smooth(train_loader, val_loader, num_epochs=50, patience=10, width=48):
    model = LightingCNN(num_classes=3, width=width, dropout_rate=0.25).to(device)

    class_counts = torch.zeros(3)
    for _, labels in train_loader:
        for label in labels:
            class_counts[label] += 1
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * 3

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    early_stopping = EarlyStopping(patience=patience, min_delta=0.001)
    train_loss_ma = MovingAverage(window_size=5)
    val_loss_ma = MovingAverage(window_size=3)

    train_losses, val_losses, val_accuracies = [], [], []
    train_losses_smooth, val_losses_smooth, learning_rates = [], [], []

    best_val_loss = float("inf")
    best_model_state = None

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        train_loss = running_loss / max(1, len(train_loader))
        val_loss = val_loss / max(1, len(val_loader))
        val_accuracy = 100.0 * correct / max(1, total)

        train_loss_smooth_val = train_loss_ma.update(train_loss)
        val_loss_smooth_val = val_loss_ma.update(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        train_losses_smooth.append(train_loss_smooth_val)
        val_losses_smooth.append(val_loss_smooth_val)
        learning_rates.append(optimizer.param_groups[0]["lr"])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())

        scheduler.step()

        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        print(f"Train Loss: {train_loss:.4f} (smooth: {train_loss_smooth_val:.4f})")
        print(f"Val Loss:   {val_loss:.4f} (smooth: {val_loss_smooth_val:.4f})")
        print(f"Val Acc:    {val_accuracy:.2f}%")
        print(f"LR:         {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 60)

        if early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch + 1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Loaded best model with validation loss: {best_val_loss:.4f}")

    return (
        model,
        train_losses,
        val_losses,
        val_accuracies,
        train_losses_smooth,
        val_losses_smooth,
        learning_rates,
        best_val_loss,
    )


def evaluate_model(model, test_loader, class_names):
    model.eval()
    all_predictions, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    unique_labels = sorted(list(set(all_labels + all_predictions)))
    class_names_list = [class_names[i] for i in unique_labels]

    print("Classification Report:")
    print(f"Classes present: {unique_labels}")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=unique_labels,
            target_names=class_names_list,
        )
    )

    cm = confusion_matrix(all_labels, all_predictions, labels=unique_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names_list,
        yticklabels=class_names_list,
    )
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("output/confusion_matrix_cnn.png")

    return all_predictions, all_labels


def save_checkpoint(model, path, width):
    ckpt = {
        "model_state": model.state_dict(),
        "width": width,
        "num_classes": 3,
        "arch": "LightingCNN",
    }
    torch.save(ckpt, path)
    print(f"Saved checkpoint: {path}")


def load_trained_model(model_path="models/lighting_cnn_classifier.pth"):
    ckpt = torch.load(model_path, map_location=device)
    assert ckpt.get("arch") == "LightingCNN", "Checkpoint architecture mismatch."

    model = LightingCNN(
        num_classes=ckpt["num_classes"], width=ckpt["width"], dropout_rate=0.0
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def predict_single_image(model, image_path, class_names, transform):
    image = Image.open(image_path).convert("RGB")
    original_image = image.copy()

    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = int(predicted.item())
    return {
        "predicted_class": predicted_class,
        "class_name": class_names[predicted_class],
        "confidence": float(confidence.item()),
        "all_probabilities": probabilities[0].cpu().numpy(),
        "original_image": original_image,
    }


def visualize_predictions(results, class_names):
    n_images = len(results)
    cols = min(3, n_images)
    fig, axes = plt.subplots(2, cols, figsize=(5 * cols, 10))
    if n_images == 1:
        axes = axes.reshape(2, 1)

    for i, (filename, result) in enumerate(results[:3]):
        img_ax = axes[0, i] if cols > 1 else axes[0, 0]
        prob_ax = axes[1, i] if cols > 1 else axes[1, 0]

        img_ax.imshow(result["original_image"])
        img_ax.set_title(
            f"{filename}\nPredicted: {result['class_name']}\nConfidence: {result['confidence']:.3f}",
            fontsize=10,
        )
        img_ax.axis("off")

        class_names_list = [class_names[j] for j in range(len(class_names))]
        bars = prob_ax.bar(class_names_list, result["all_probabilities"])
        prob_ax.set_title("Class Probabilities", fontsize=10)
        prob_ax.set_ylim(0, 1)
        prob_ax.tick_params(axis="x", rotation=45)

        predicted_idx = result["predicted_class"]
        bars[predicted_idx].set_alpha(0.85)

        for bar in bars:
            height = bar.get_height()
            prob_ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig("output/sample_predictions.png")


def test_folder_images(
    test_folder_path, model_path="models/lighting_cnn_classifier.pth"
):
    class_names = CLASS_NAMES
    print("Loading trained CNN model...")
    try:
        model = load_trained_model(model_path)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    test_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    if not os.path.exists(test_folder_path):
        print(f"Test folder '{test_folder_path}' not found.")
        return

    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(test_folder_path, ext)))

    if not image_files:
        print(f"No image files found in '{test_folder_path}'.")
        return

    print(f"\nTesting {len(image_files)} images...")
    print("=" * 60)

    results = []
    for i, image_path in enumerate(image_files[:20]):
        filename = os.path.basename(image_path)
        print(f"\nTesting image {i + 1}: {filename}")

        try:
            result = predict_single_image(
                model, image_path, class_names, test_transform
            )
            results.append((filename, result))

            print(f"Prediction: {result['class_name'].upper()}")
            print(f"Confidence: {result['confidence']:.3f}")
            print("All probabilities:")
            for class_id, class_name in class_names.items():
                prob = result["all_probabilities"][class_id]
                bar = "█" * int(prob * 20)
                print(f"   {class_name:10}: {prob:.3f} {bar}")

        except Exception as e:
            print(f"Error processing {filename}: {e}")

    if results:
        visualize_predictions(results, class_names)


# CLI entry point for training the CNN classifier.
def main():
    torch.manual_seed(42)

    print("Building labeled dataset from fixed folders...")
    df = build_labeled_dataframe()
    class_dist = df["class_name"].value_counts().to_dict()

    train_df, temp_df = train_test_split(
        df, test_size=0.3, random_state=42, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42, stratify=temp_df["label"]
    )
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.33), ratio=(0.3, 3.3)),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dataset = LightingDataset(train_df, transform=train_transform)
    val_dataset = LightingDataset(val_df, transform=val_transform)
    test_dataset = LightingDataset(test_df, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True
    )

    print("Training lightweight CNN...")
    width = 48
    num_epochs = 50
    (
        model,
        train_losses,
        val_losses,
        val_accuracies,
        train_losses_smooth,
        val_losses_smooth,
        learning_rates,
        best_val_loss,
    ) = train_model_smooth(
        train_loader, val_loader, num_epochs=num_epochs, patience=10, width=width
    )

    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    plt.figure(figsize=(12, 8))
    plt.plot(train_losses, alpha=0.3, label="Train Loss (raw)")
    plt.plot(train_losses_smooth, linewidth=2, label="Train Loss (smooth)")
    plt.plot(val_losses, alpha=0.3, label="Val Loss (raw)")
    plt.plot(val_losses_smooth, linewidth=2, label="Val Loss (smooth)")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/training_curves_cnn.png")

    plt.figure(figsize=(8, 6))
    plt.plot(learning_rates, linewidth=2)
    plt.title("Learning Rate Schedule")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/learning_rate_schedule_cnn.png")

    print("Evaluating on test set...")
    _preds, _labels = evaluate_model(model, test_loader, CLASS_NAMES)

    save_checkpoint(model, "models/lighting_cnn_classifier.pth", width=width)

    layer_counts = count_model_layers(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    epochs_run = len(train_losses)
    best_val_acc = max(val_accuracies) if val_accuracies else 0.0
    best_val_epoch = (val_accuracies.index(best_val_acc) + 1) if val_accuracies else 0
    final_train_loss = train_losses_smooth[-1] if train_losses_smooth else None
    final_val_loss = val_losses_smooth[-1] if val_losses_smooth else None
    early_stopped = epochs_run < num_epochs
    lr_start = learning_rates[0] if learning_rates else None
    lr_end = learning_rates[-1] if learning_rates else None

    report_fields = [
        "timestamp",
        "model_arch",
        "width",
        "total_params",
        "trainable_params",
        "layers_total_listed",
        "layers_conv2d",
        "layers_linear",
        "layers_batchnorm2d",
        "layers_relu",
        "layers_maxpool2d",
        "epochs_run",
        "early_stopped",
        "best_val_loss",
        "best_val_acc",
        "best_val_epoch",
        "final_train_loss_smooth",
        "final_val_loss_smooth",
        "lr_start",
        "lr_end",
        "batch_size_train",
        "batch_size_val",
        "train_size",
        "val_size",
        "test_size",
        "class_distribution",
    ]

    report_row = {
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "model_arch": "LightingCNN",
        "width": width,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "layers_total_listed": layer_counts["total_listed_layers"],
        "layers_conv2d": layer_counts["conv2d"],
        "layers_linear": layer_counts["linear"],
        "layers_batchnorm2d": layer_counts["batchnorm2d"],
        "layers_relu": layer_counts["relu"],
        "layers_maxpool2d": layer_counts["maxpool2d"],
        "epochs_run": epochs_run,
        "early_stopped": early_stopped,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "best_val_epoch": best_val_epoch,
        "final_train_loss_smooth": final_train_loss,
        "final_val_loss_smooth": final_val_loss,
        "lr_start": lr_start,
        "lr_end": lr_end,
        "batch_size_train": train_loader.batch_size,
        "batch_size_val": val_loader.batch_size,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "class_distribution": json.dumps(class_dist, sort_keys=True),
    }

    append_training_report_csv(REPORT_CSV, report_row, report_fields)
    print(f"[REPORT] Appended training summary to {REPORT_CSV}")

    test_images_dir = "./test_images"
    if os.path.exists(test_images_dir):
        print("Testing trained model on ./test_images")
        test_folder_images(
            test_images_dir, model_path="models/lighting_cnn_classifier.pth"
        )

    print("Training and evaluation completed.")


if __name__ == "__main__":
    main()
