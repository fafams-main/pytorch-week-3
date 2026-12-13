import numpy as np
import pytest
import torch
from torchvision.models import resnet18, ResNet18_Weights
from model.data import train_transform,val_transform, load_data, split_data, save_split_indices
from model.dataloader import create_dataloaders, load_data_dataloader, load_data_dataloader_test_set



def test_dataloaders():
    train_data, val_data = load_data()
    train_loader, val_loader,train_data.classes = load_data_dataloader()
    batch_size = 32
    assert len(train_loader) == 92
    assert len(val_loader) == 23
    assert batch_size == 32

def test_create_dataloaders():
    train_data, val_data = load_data()
    train_loader, val_loader = create_dataloaders(train_data, val_data)
    batch_size = 32
    assert len(train_loader) == 92
    assert len(val_loader) == 23
    assert batch_size == 32

def test_load_data_dataloader_test_set():
    test_loader = load_data_dataloader_test_set()
    batch_size = 32
    assert len(test_loader) == 115
    assert batch_size == 32