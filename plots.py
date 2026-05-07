import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def plot_learning_curve(history, output_dir):
    epochs = range(1, len(history["train_acc"]) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], marker="o", label="Validation Accuracy")
    plt.plot(epochs, history["train_loss"], linestyle="--", marker="s", label="Train Loss")
    plt.plot(epochs, history["val_loss"], linestyle="--", marker="s", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Score / Loss")
    plt.title("Training Output: Accuracy Increase and Loss Decrease")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "learning_curve.png"), dpi=200)
    plt.close()

def plot_confusion_matrix(cm, output_dir):
    disp = ConfusionMatrixDisplay(confusion_matrix=np.array(cm), display_labels=["Real", "Fake"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("CNN Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

def plot_sample_predictions(dataset, model, device, output_dir, n=8):
    import torch
    model.eval()
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.flatten()

    with torch.no_grad():
        for i in range(n):
            x, y = dataset[i]
            logits = model(x.unsqueeze(0).to(device))
            prob = torch.sigmoid(logits).item()
            pred = 1 if prob >= 0.5 else 0

            axes[i].imshow(x.squeeze(0), cmap="gray")
            axes[i].axis("off")
            axes[i].set_title(f"True: {'Fake' if y.item()==1 else 'Real'}\nPred: {'Fake' if pred==1 else 'Real'} ({prob:.2f})")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sample_predictions.png"), dpi=200)
    plt.close()
