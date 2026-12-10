import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F 
import matplotlib.pyplot as plt
from .dataloader import load_data_dataloader_test_set
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score,recall_score, precision_score, f1_score, confusion_matrix,average_precision_score
from .dataloader import load_data_dataloader
from .train import PetCNN
from sklearn.dummy import DummyClassifier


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
    model = PetCNN()
    train_loader,val_loader = load_data_dataloader()
    y_val = torch.cat([y for x, y in val_loader], dim=0)
    train_losses, val_losses, best_val_loss, best_epoch, epochs,epoch,average_train_loss, average_val_loss = model.fit(train_loader, val_loader, epochs=1,resume_train=False,random_state=random_state)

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

def trivial_baseline_classifier():
    train_loader,val_loader = load_data_dataloader()
    x_train = torch.cat([x for x, y in train_loader], dim=0).flatten(start_dim=1)
    y_train = torch.cat([y for x, y in train_loader], dim=0)
    x_val = torch.cat([x for x, y in val_loader], dim=0).flatten(start_dim=1)
    y_val = torch.cat([y for x, y in val_loader], dim=0)
    x_train = x_train.numpy()
    y_train = y_train.numpy()
    x_val = x_val.numpy()
    y_val = y_val.numpy()
    dummy_clf = DummyClassifier(strategy='most_frequent')
    dummy_clf.fit(x_train, y_train)
    dummy_predictions = dummy_clf.predict(x_val)
    trivial_accuracy = accuracy_score(y_val, dummy_predictions)
    trivial_recall = recall_score(y_val, dummy_predictions, average='macro',zero_division=0)
    trivial_precision = precision_score(y_val, dummy_predictions, average='macro',zero_division=0)
    trivial_f1 = f1_score(y_val, dummy_predictions, average='macro',zero_division=0)
    print ("Accuracy for trivial baseline classifier")
    print(f" Accuracy: {trivial_accuracy:.4f}, Recall: {trivial_recall:.4f}, Precision: {trivial_precision:.4f}, F1: {trivial_f1:.4f}")

    return dummy_clf, trivial_accuracy, trivial_recall, trivial_precision, trivial_f1







def main():
    
    model, model_probabilities, y_val, results, train_losses, val_losses, best_epoch = train_threshold_classifier(random_state=67)
    plot_losses(train_losses, val_losses, best_epoch, save_path="loss_curve_test.png")


    print(f" Accuracy: {results['accuracy']:.4f}, Recall: {results['recall']:.4f}, Precision: {results['precision']:.4f}, F1: {results['f1']:.4f}")

    print("confusion matrix for model ")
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
    ax.set_title("CNN classifier from scratch Confusion Matrix")

    plt.tight_layout()
    plt.savefig("CNN_confusion_matrix_67_test.png",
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
    dummy_clf, accuracy, recall, precision, f1 = trivial_baseline_classifier()