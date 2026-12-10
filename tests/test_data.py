import numpy as np
import pytest
import torch
from torchvision.models import resnet18, ResNet18_Weights
from model.data import train_transform,val_transform, load_data, split_data, save_split_indices


weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

preprocess = val_transform()

def test_load_data():
    train_data, val_data = load_data()
    assert len(train_data) == 3680
    assert len(val_data) == 3680

def test_split_data():
    train_data, val_data = load_data()
    train_subset, val_subset, _, _ = split_data(train_data, val_data)
    assert len(train_subset) == 2944
    assert len(val_subset) == 736

def test_train_and_test_are_disjoint():
    train_data, val_data = load_data()
    _, _, train_idx, val_idx = split_data(train_data, val_data)
    assert set(train_idx).isdisjoint(set(val_idx)) # this checks that the train and validation indices are disjoint
    
def test_shapes_and_types():
    train_data, val_data = load_data()
    train_subset, val_subset, _, _  = split_data(train_data, val_data)

    image, label = train_subset[0]
    
    assert isinstance(label, int)
    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32


