import torch
import torch.nn.functional as F
import joblib
from .dataloader import load_data_dataloader_test_set
from .train import PetCNN
from sklearn.metrics import accuracy_score,recall_score, precision_score, f1_score, confusion_matrix,average_precision_score
import numpy as np




def predict(train_threshold_classifier, x_test, threshold):
    probabilities = train_threshold_classifier.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return predictions

def evaluate_train_model():
    model = PetCNN()
    checkpoint = torch.load('best_model_42.pth', map_location=torch.device('cpu'), weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    test_loader = load_data_dataloader_test_set()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            outputs = model(x_batch)
            predictions = outputs.argmax(dim=1)
            all_predictions.append(predictions)
            all_labels.append(y_batch)

        all_predictions = torch.cat(all_predictions).numpy()
        all_labels = torch.cat(all_labels).numpy()

        test_set_accuracy = accuracy_score(all_labels, all_predictions)
        test_set_recall = recall_score(all_labels, all_predictions, average='macro')
        test_set_precision = precision_score(all_labels, all_predictions, average='macro')
        test_set_f1 = f1_score(all_labels, all_predictions, average='macro')
        print(f"Test Images processed:",len(all_labels))
        print(f"Test Images Correctly Classified:", np.sum(all_labels == all_predictions))
        results = {
            'accuracy': test_set_accuracy,
            'recall': test_set_recall,
            'precision': test_set_precision,
            'f1': test_set_f1,
        }
        return results

def main():
    results = evaluate_train_model()
    print(f"Train Test Classifier Test Accuracy: {results['accuracy']:.4f}")
    print(f"Train Test Classifier Test Recall: {results['recall']:.4f}")
    print(f"Train Test Classifier Test Precision: {results['precision']:.4f}")
    print(f"Train Test Classifier Test F1: {results['f1']:.4f}")

if __name__ == "__main__":
    main()

