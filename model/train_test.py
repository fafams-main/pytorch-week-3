import torch
import torch.nn.functional as F
import joblib
from .dataloader import load_data_dataloader_test_set
from .train import PetCNN
from sklearn.metrics import accuracy_score,recall_score, precision_score, f1_score, confusion_matrix,average_precision_score
import numpy as np
from sklearn.metrics import classification_report

def evaluate_train_model():
    model = PetCNN()
    checkpoint = torch.load('checkpoints/best_model_67.pth', map_location=torch.device('cpu'), weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    test_loader = load_data_dataloader_test_set()
    target_names = checkpoint.get('class_names', [])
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

        classification_rep = classification_report(all_labels, all_predictions,target_names=target_names ,output_dict=True)

        print(f"Test Images processed:",len(all_labels))
        print(f"Test Images Correctly Classified:", np.sum(all_labels == all_predictions))
        results = {
            'accuracy': test_set_accuracy,
            'recall': test_set_recall,
            'precision': test_set_precision,
            'f1': test_set_f1,
            'classification_report': classification_rep
        }
        return results

def breed_classification_report(classification_rep):
    breed_class = []
    sorted_breeds = sorted(classification_rep.keys())
    for breed in sorted_breeds:
        if breed not in ['accuracy', 'macro avg', 'weighted avg']:
            breed_class.append({
                'breed': breed,
                'precision': classification_rep[breed]['precision'],
                'recall': classification_rep[breed]['recall'],
                'f1-score': classification_rep[breed]['f1-score'],
                'support': classification_rep[breed]['support'],
                'correctly_classified': classification_rep[breed]['support'] * classification_rep[breed]['recall']
            })
    return breed_class

def breed_classification_sort_by_recall(classification_rep):
    breed_class = breed_classification_report(classification_rep)
    sorted_breeds = sorted(breed_class, key=lambda x: x['recall'],  reverse=False)[:5]
    return sorted_breeds


def main():
    results = evaluate_train_model()
    print(f"Train Test Classifier Test Accuracy: {results['accuracy']:.4f}")
    print(f"Train Test Classifier Test Recall: {results['recall']:.4f}")
    print(f"Train Test Classifier Test Precision: {results['precision']:.4f}")
    print(f"Train Test Classifier Test F1: {results['f1']:.4f}")


    sorted_breeds = breed_classification_sort_by_recall(results['classification_report'])
    for breed in sorted_breeds:
        print(f"  {breed['breed']}: Recall = {breed['recall']:.4f}, Precision = {breed['precision']:.4f}, F1 = {breed['f1-score']:.4f}")

if __name__ == "__main__":
    main()

