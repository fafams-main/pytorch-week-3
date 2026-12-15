import pytest
import os
import torch
from model.resnet_frozen_train import ResNet
from model.data import val_transform
from torchvision.models import ResNet18_Weights, resnet18
from model.data import preprocessed_mean, preprocessed_std
from PIL import Image


def test_blank_image():

    preprocess = val_transform()

    blank_image = Image.new('RGB', (300,300))
    transform = ResNet18_Weights.DEFAULT.transforms()

    val_image = preprocess(blank_image)
    transformed_image = transform(blank_image)

    torch.testing.assert_close(val_image, transformed_image)