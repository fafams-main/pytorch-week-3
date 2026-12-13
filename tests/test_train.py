import pytest
import os
import torch
from model.resnet_fine_tune_train import ResNet
from model.dataloader import load_data_dataloader


def test_resume_training(tmp_path):
    train_loader,val_loader,_ = load_data_dataloader()
    output_dir = tmp_path
    
    model_a = ResNet()
    
    model_a.fit(train_loader,val_loader,random_state=42, epochs=2, resume_train=False,output_dir = output_dir)

    assert model_a.last_epoch == 1, "Training did not complete the expected number of epochs."
    
    resume_train = ResNet()
    resume_train.fit(train_loader,val_loader,random_state=42, epochs=3, resume_train=True,output_dir = output_dir)

    assert resume_train.last_epoch == 2, "Resumed training did not complete the expected number of epochs."

