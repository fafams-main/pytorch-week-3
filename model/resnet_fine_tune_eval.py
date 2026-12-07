import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F 
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,recall_score,ConfusionMatrixDisplay ,precision_score, f1_score, confusion_matrix,average_precision_score
from .dataloader import load_data_dataloader
from .resnet_fine_tune_train import ResNet


def predict_train_proba(model, val_loader):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            predictions = model(x_batch)
            probabilities.append(F.softmax(predictions, dim=1).cpu().numpy())
    print("predict shape",predictions.shape)
    print("probability shape",F.softmax(predictions, dim=1).shape)
    return np.concatenate(probabilities)




def train_threshold_classifier(random_state):
    torch.manual_seed(random_state)
    model = ResNet()
    train_loader,val_loader = load_data_dataloader()
    y_val = torch.cat([y for x, y in val_loader], dim=0)
    train_losses, val_losses, best_val_loss, best_epoch, epochs,epoch,average_train_loss, average_val_loss = model.fit(train_loader, val_loader, epochs=40,resume_train=False,random_state=random_state)

    model_probabilities =(predict_train_proba(model, val_loader))

    predictions = np.argmax(model_probabilities,axis=1).astype(int)
    train_accuracy = accuracy_score(y_val, predictions)
    train_recall = recall_score(y_val, predictions, average='macro')
    train_precision = precision_score(y_val, predictions, average='macro')
    train_f1 = f1_score(y_val, predictions, average='macro')

    results = {
        'accuracy': train_accuracy,
        'recall': train_recall,
        'precision': train_precision,
        'f1': train_f1,
    }
    return model, model_probabilities, y_val, results, train_losses, val_losses, best_epoch





def main():
    
    model, model_probabilities, y_val, results, train_losses, val_losses, best_epoch = train_threshold_classifier(random_state=42)
    plot_losses(train_losses, val_losses, best_epoch, save_path="resnet_fine_tune.png")

    torch.save({
        "model_state": model.state_dict(),
        }, "best_model_42_ResNet_fine_tune.pth")

    print(f" Accuracy: {results['accuracy']:.4f}, Recall: {results['recall']:.4f}, Precision: {results['precision']:.4f}, F1: {results['f1']:.4f}")

    print("confusion matrix for ResNet fine tune model")
    predictions = np.argmax(model_probabilities , axis=1).astype(int)
    matrix = confusion_matrix(y_val, predictions)
    print(matrix)
    
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=range(37)
    )

    display.plot(cmap="Blues", xticks_rotation="vertical", values_format="d")
    plt.title("ResNet Fine Tune Confusion Matrix")
    plt.tight_layout()
    plt.show()



def plot_losses(train_losses, val_losses, best_epoch, save_path=None):
    epochs_range = range(1, len(train_losses) + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(epochs_range, train_losses, label="Train loss")
    plt.plot(epochs_range, val_losses, label="Val loss")

    plt.axvline(best_epoch + 1, color="gray", linestyle="--", label=f"Best epoch ({best_epoch + 1})")
    plt.scatter(best_epoch + 1, val_losses[best_epoch], color="red", zorder=5)

    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Training vs validation loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()



def plot_metric(values, best_epoch, name):
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(values) + 1), values, label=name)
    plt.axvline(best_epoch + 1, color="gray", linestyle="--", label="Best-loss epoch")
    plt.xlabel("Epoch")
    plt.ylabel(name)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()