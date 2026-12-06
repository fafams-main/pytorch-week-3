import torch
import os
from torch.utils.data import DataLoader, Dataset
from .data import load_data , split_data

torch.manual_seed(42)



def load_data_dataloader():
    train_data, val_data = load_data()
    train_subset, val_subset, train_idx, val_idx = split_data(train_data, val_data)
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

    return train_loader, val_loader

train_loader, val_loader = load_data_dataloader()

print(f"Train loader length: {len(train_loader)}")
print(f"Validation loader length: {len(val_loader)}")

def create_dataloaders(train_data, val_data, batch_size=64):
    generator = torch.Generator()
    generator.manual_seed(42)
    train_loader, val_loader = load_data_dataloader()
    return train_loader, val_loader

images, labels = next(iter(train_loader))

print(images.shape)
print(labels.shape)
print(labels.min())
print(labels.max())
print(train_loader.dataset.dataset.classes)
