import os
import glob
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
import torch.nn.functional as F

Image.MAX_IMAGE_PIXELS = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Cluster paths for day/twilight/night datasets; update manually for your environment.
DAY_DIR = "/home/vault/v123be/v123be23/data/day"
TWILIGHT_DIR = "/home/vault/v123be/v123be23/data/twilight"
NIGHT_DIR = "/home/vault/v123be/v123be23/data/night"

CLASS_NAMES = {
    0: "day",
    1: "twilight",
    2: "night",
}

CLASS_DIRS = {
    0: DAY_DIR,
    1: TWILIGHT_DIR,
    2: NIGHT_DIR,
}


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
        label = self.df.iloc[idx]["label"]
        image = Image.open(filepath).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


class LightingClassifier(nn.Module):
    def __init__(self, num_classes=3, dropout_rate=0.5):
        super(LightingClassifier, self).__init__()
        self.resnet = models.resnet18(pretrained=False)
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    # Forward pass to logits.
    def forward(self, x):
        return self.resnet(x)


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
        self.window_size = window_size
        self.values = deque(maxlen=window_size)

    # Update the moving average with a new value.
    def update(self, value):
        self.values.append(value)
        return sum(self.values) / len(self.values)


# Recursively collect image files under a base directory.
def get_image_files_recursive(base_dir):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    files = []
    for root, _, filenames in os.walk(base_dir):
        for f in filenames:
            if f.lower().endswith(exts):
                files.append(os.path.join(root, f))
    return files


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


# Train the ResNet classifier with smoothing and early stopping.
def train_model_smooth(train_loader, val_loader, num_epochs=50, patience=10):
    model = LightingClassifier(num_classes=3, dropout_rate=0.5).to(device)
    class_counts = torch.zeros(3)
    for _, labels in train_loader:
        for label in labels:
            class_counts[label] += 1
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * 3
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )
    early_stopping = EarlyStopping(patience=patience, min_delta=0.001)
    train_loss_ma = MovingAverage(window_size=5)
    val_loss_ma = MovingAverage(window_size=3)
    train_losses = []
    val_losses = []
    val_accuracies = []
    train_losses_smooth = []
    val_losses_smooth = []
    learning_rates = []
    best_val_loss = float("inf")
    best_model_state = None
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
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
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        train_loss = running_loss / len(train_loader)
        val_loss = val_loss / len(val_loader)
        val_accuracy = 100 * correct / total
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
            best_model_state = model.state_dict().copy()
        scheduler.step()
        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        print(f"Train Loss: {train_loss:.4f} (smooth: {train_loss_smooth_val:.4f})")
        print(f"Val Loss: {val_loss:.4f} (smooth: {val_loss_smooth_val:.4f})")
        print(f"Val Acc: {val_accuracy:.2f}%")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 60)
        if early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch + 1}")
            break
    if best_val_loss < float("inf") and best_model_state is not None:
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
    )


# Evaluate the model and print metrics.
def evaluate_model(model, test_loader, class_names):
    model.eval()
    all_predictions = []
    all_labels = []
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
    plt.savefig("output/confusion_matrix.png")
    return all_predictions, all_labels


def load_trained_model(
    model_path="models/lighting_classifier_smooth.pth", num_classes=3
):
    model = LightingClassifier(num_classes=num_classes, dropout_rate=0.5).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def predict_single_image(model, image_path, class_names, transform):
    image = Image.open(image_path).convert("RGB")
    original_image = image.copy()
    if transform:
        image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        predicted_class = predicted.item()
        confidence_score = confidence.item()
        all_probs = probabilities[0].cpu().numpy()
    return {
        "predicted_class": predicted_class,
        "class_name": class_names[predicted_class],
        "confidence": confidence_score,
        "all_probabilities": all_probs,
        "original_image": original_image,
    }


def visualize_predictions(results, class_names):
    n_images = len(results)
    cols = min(3, n_images)
    fig, axes = plt.subplots(2, cols, figsize=(5 * cols, 10))
    if n_images == 1:
        axes = axes.reshape(2, 1)
    elif n_images == 2:
        axes = axes.reshape(2, 2)
    for i, (filename, result) in enumerate(results[:3]):
        if n_images == 1:
            img_ax = axes[0, 0]
            prob_ax = axes[1, 0]
        else:
            img_ax = axes[0, i]
            prob_ax = axes[1, i]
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
        bars[predicted_idx].set_alpha(0.8)
        for j, bar in enumerate(bars):
            height = bar.get_height()
            prob_ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    for i in range(len(results), 3):
        if n_images > 1 and i < axes.shape[1]:
            axes[0, i].axis("off")
            axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig("output/sample_predictions.png")


def test_folder_images(test_folder_path):
    class_names = CLASS_NAMES
    print("Loading trained model...")
    try:
        model = load_trained_model(
            "models/lighting_classifier_smooth.pth", num_classes=3
        )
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
    for i, image_path in enumerate(image_files):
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


def batch_test_folder(folder_path):
    print(f"Testing all images in folder: {folder_path}")
    class_names = CLASS_NAMES
    model = load_trained_model("models/lighting_classifier_smooth.pth", num_classes=3)
    test_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))
    if not image_files:
        print("No image files found in the folder.")
        return
    print(f"Found {len(image_files)} images")
    results_summary = {name: 0 for name in class_names.values()}
    for i, image_path in enumerate(image_files[:10]):
        filename = os.path.basename(image_path)
        try:
            result = predict_single_image(
                model, image_path, class_names, test_transform
            )
            predicted_class = result["class_name"]
            results_summary[predicted_class] += 1
            print(
                f"{i + 1:2d}. {filename:30} → {predicted_class:10} (conf: {result['confidence']:.3f})"
            )
        except Exception as e:
            print(f"{i + 1:2d}. {filename:30} → ERROR: {e}")
    print("\nSummary:")
    for class_name, count in results_summary.items():
        print(f"  {class_name:10}: {count} images")


# CLI entry point for training the ResNet classifier.
def main():
    print("Building labeled dataset from fixed folders...")
    df = build_labeled_dataframe()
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
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    print("Training model with smoothing...")
    (
        model,
        train_losses,
        val_losses,
        val_accuracies,
        train_losses_smooth,
        val_losses_smooth,
        learning_rates,
    ) = train_model_smooth(train_loader, val_loader, num_epochs=50, patience=10)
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
    plt.savefig("output/training_curves.png")
    plt.figure(figsize=(8, 6))
    plt.plot(learning_rates, linewidth=2)
    plt.title("Learning Rate Schedule")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/learning_rate_schedule.png")
    print("Evaluating on test set...")
    predictions, labels = evaluate_model(model, test_loader, CLASS_NAMES)
    torch.save(model.state_dict(), "models/lighting_classifier_smooth.pth")
    print("Model saved as 'models/lighting_classifier_smooth.pth'")
    test_images_dir = "./test_images"
    if os.path.exists(test_images_dir):
        print("Testing trained model on ./test_images")
        test_folder_images(test_images_dir)
    print("Training and evaluation completed")


if __name__ == "__main__":
    main()
