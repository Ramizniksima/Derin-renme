import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import SyntheticDeepfakeDataset
from model import SmallCNN
from train import train_one_epoch, evaluate
from plots import plot_learning_curve, plot_confusion_matrix, plot_sample_predictions

def main():
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    seed = 42
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    dataset = SyntheticDeepfakeDataset(n_samples=1000, image_size=64, seed=seed)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = SmallCNN().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    epochs = 12
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = evaluate(model, val_loader, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")

    final_metrics = evaluate(model, val_loader, loss_fn, device)

    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=4, ensure_ascii=False)

    torch.save(model.state_dict(), os.path.join(output_dir, "trained_model.pth"))

    plot_learning_curve(history, output_dir)
    plot_confusion_matrix(final_metrics["confusion_matrix"], output_dir)
    plot_sample_predictions(val_ds, model, device, output_dir)

    print("\nFinal Metrics:")
    print(json.dumps(final_metrics, indent=4))
    print("\nOutputs saved to:", output_dir)

if __name__ == "__main__":
    main()
