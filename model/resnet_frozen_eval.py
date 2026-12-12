import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F 
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,recall_score,precision_score, f1_score, confusion_matrix
from .dataloader import load_data_dataloader
from .resnet_frozen_train import ResNet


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

    model = ResNet(weights=None)
    train_loader,val_loader,class_names = load_data_dataloader()

    y_val = torch.cat([y for x, y in val_loader], dim=0)

    checkpoint = torch.load(f'best_model_{random_state}_resnet_frozen.pth', map_location=torch.device('cpu'), weights_only=True)
    model.load_state_dict(checkpoint['model_state'])

    model.class_names = checkpoint.get('class_names', [])
    model.num_classes = checkpoint.get('num_classes', 37)
    model.input_size = checkpoint.get('input_size', (3, 224, 224))
    model.mean = checkpoint.get('mean', [0.485, 0.456, 0.406])
    model.std = checkpoint.get('std', [0.229, 0.224, 0.225])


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
        'class_names': class_names,
        'input_size': model.input_size,
        'mean': model.mean,
        'std': model.std
    }
    return model, model_probabilities, y_val, results,





def main():
    
    model, model_probabilities, y_val, results= train_threshold_classifier(random_state=67)


    torch.save({
        "model_state": model.state_dict(),
        }, f"best_model_67_ResNet_frozen_eval.pth")

    print(f" Accuracy: {results['accuracy']:.4f}, Recall: {results['recall']:.4f}, Precision: {results['precision']:.4f}, F1: {results['f1']:.4f}")

    print("confusion matrix for resnet frozen model")
    predictions = np.argmax(model_probabilities , axis=1).astype(int)
    matrix = confusion_matrix(y_val, predictions)
    print(matrix)

    fig, ax = plt.subplots(figsize=(18, 16))

    ax.imshow(np.ones_like(matrix), cmap="gray", vmin=0, vmax=1)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]),
                    ha="center", va="center", fontsize=6)

    ax.set_xticks(range(37))
    ax.set_yticks(range(37))
    ax.set_xticklabels(range(37), rotation=90)
    ax.set_yticklabels(range(37))

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("ResNet Frozen Confusion Matrix")

    plt.tight_layout()
    plt.savefig("resnet_frozen_confusion_matrix_67.png",
                dpi=300, bbox_inches="tight")
    plt.close()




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
    plt.close()



def plot_metric(values, best_epoch, name):
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(values) + 1), values, label=name)
    plt.axvline(best_epoch + 1, color="gray", linestyle="--", label="Best-loss epoch")
    plt.xlabel("Epoch")
    plt.ylabel(name)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.close()



if __name__ == "__main__":
    main()