import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F 
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,recall_score, precision_score, f1_score, confusion_matrix
from .dataloader import load_data_dataloader
from .train import PetCNN
from sklearn.dummy import DummyClassifier


def predict_val_proba(model, val_loader):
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

    _,val_loader,class_names = load_data_dataloader()

    model = PetCNN(class_names=class_names)
    y_val = torch.cat([y for x, y in val_loader], dim=0)

    checkpoint = torch.load(f'checkpoints/best_model_{random_state}.pth', map_location=torch.device('cpu'), weights_only=True)
    model.load_state_dict(checkpoint['model_state'])

    model_probabilities =(predict_val_proba(model, val_loader))

    predictions = np.argmax(model_probabilities,axis=1).astype(int)
    val_accuracy = accuracy_score(y_val, predictions)
    val_recall = recall_score(y_val, predictions, average='macro')
    val_precision = precision_score(y_val, predictions, average='macro')
    val_f1 = f1_score(y_val, predictions, average='macro')

    results = {
        'accuracy': val_accuracy,
        'recall': val_recall,
        'precision': val_precision,
        'f1': val_f1,
    }
    return model, model_probabilities, y_val, results,

def trivial_baseline_classifier():
    train_loader,val_loader,class_names = load_data_dataloader()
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
    print ("Validation Accuracy for trivial baseline classifier")
    print(f" Validation Accuracy: {trivial_accuracy:.4f}, Validation Recall: {trivial_recall:.4f}, Validation Precision: {trivial_precision:.4f}, Validation F1: {trivial_f1:.4f}")

    return dummy_clf, trivial_accuracy, trivial_recall, trivial_precision, trivial_f1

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
                'support': classification_rep[breed]['support']
            })
    return breed_class

def breed_classification_sort_by_recall(classification_rep):
    breed_class = breed_classification_report(classification_rep)
    sorted_breeds = sorted(breed_class, key=lambda x: x['recall'], reverse=False)[:5]
    return sorted_breeds