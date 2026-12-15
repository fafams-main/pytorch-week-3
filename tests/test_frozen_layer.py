import pytest
import os
import torch
from model.resnet_frozen_train import ResNet
from model.dataloader import load_data_dataloader
from torchvision.models import ResNet18_Weights, resnet18
from model.data import preprocessed_mean, preprocessed_std

def test_frozen_layer_test_unchanged():
    train_loader,val_loader,_ = load_data_dataloader()
    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    model = ResNet()
    model.resnet.eval()
    original_weights = model.state_dict().items()
    
    cloned_weights = {}
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-3)


    for name, param in model.resnet.named_parameters():
        if not param.requires_grad:
            cloned_weights[name + "resnet."] = param.clone()
            print(f"Layer {name} is frozen.")

    for name, param in original_weights:
        if "running_mean" in name or "running_var" in name or "num_batches_tracked" in name:
            cloned_weights[name] = param.clone()

    for x,y in train_loader:  
        optimizer.zero_grad()
        outputs = model(x)
        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()  

        break



    for name, param in model.resnet.named_parameters():
        if not param.requires_grad:
            assert torch.equal(cloned_weights[name + "resnet."], param), f"Layer {name} has changed during training."

    for name, param in model.resnet.named_buffers():
        if "running_mean" in name or "running_var" in name or "num_batches_tracked" in name:
            assert torch.equal(cloned_weights["resnet." + name], param), f"Buffer {name} has changed during training."

            

    

