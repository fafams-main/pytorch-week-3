import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F 
import matplotlib.pyplot as plt
import os
import time
from torchvision.models import ResNet18_Weights, resnet18
from .data import preprocessed_mean, preprocessed_std
torch.manual_seed(67)


class ResNet(nn.Module):
    def __init__(self, num_classes=37,class_names=None,weights=ResNet18_Weights.DEFAULT):
        super(ResNet, self).__init__()
        self.resnet = resnet18(weights=weights)
        self.num_classes=num_classes
        self.mean = preprocessed_mean
        self.std = preprocessed_std
        self.input_size = (3, 224, 224)
        self.class_names = class_names if class_names is not None else []  

        for param in self.resnet.parameters():
            param.requires_grad = False
            
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
        for param in self.resnet.layer4.parameters():
            param.requires_grad = True
            
        self.loss_function = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(
            list(self.resnet.fc.parameters()) + list(self.resnet.layer4.parameters()),lr=1e-3, momentum=0.9, weight_decay=1e-3
        )
        self.epochs_no_improve = 0
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.last_epoch = -1
        self.train_losses = []
        self.val_losses = []

    def forward(self, x):
        return self.resnet(x)

    def fit(self, train_loader, val_loader, epochs=50, resume_train=False, random_state=67,output_dir="checkpoints"):
        patience = 10
        os.makedirs(output_dir, exist_ok=True)
        
        checkpoint = os.path.join(output_dir, f'best_model_resnet_fine_tune_{random_state}.pth')
        latest_checkpoint = os.path.join(output_dir, f'latest_model_resnet_fine_tune_{random_state}.pth')
        
        if os.path.exists(latest_checkpoint) and resume_train:
            self.load_checkpoint(latest_checkpoint)
            print(f"Resuming training from epoch {self.last_epoch + 1}")

        total_start = time.perf_counter()
        start_epoch = self.last_epoch + 1

        total_start = time.perf_counter()
        start_epoch = self.last_epoch + 1
        epoch = self.last_epoch
        average_train_loss = self.train_losses[-1] if self.train_losses else None
        average_val_loss = self.val_losses[-1] if self.val_losses else None

        for epoch in range(start_epoch, epochs):
            self.train()
            self.resnet.eval()
            self.resnet.layer4.train()
            self.resnet.fc.train()
            train_loss = 0.0

            for x_batch, y_batch in train_loader:
                self.optimizer.zero_grad()
                predictions = self(x_batch)
                batch_loss = self.loss_function(predictions, y_batch)
                train_loss += batch_loss.item()
                batch_loss.backward()
                self.optimizer.step()

            average_train_loss = train_loss / len(train_loader)
            self.train_losses.append(average_train_loss)

            self.eval()
            val_loss = 0.0

            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    predictions = self(x_batch)
                    val_loss += self.loss_function(predictions, y_batch).item()

            average_val_loss = val_loss / len(val_loader)
            average_train_loss = train_loss / len(train_loader)

            if average_val_loss < self.best_val_loss:

                self.best_val_loss = average_val_loss
                self.best_epoch = epoch
                self.epochs_no_improve = 0

                checkpoint_data = {
                    "model_state": self.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "epoch": epoch,
                    "best_epoch": self.best_epoch,
                    "best_val_loss": self.best_val_loss,
                    "epochs_no_improve": self.epochs_no_improve,
                    "train_losses": self.train_losses,
                    "val_losses": self.val_losses,
                    "input_size": self.input_size,
                    "class_names": self.class_names,
                    "mean": self.mean,
                    "std": self.std,
                    "num_classes": self.num_classes
                }

                torch.save(checkpoint_data, checkpoint)

            else:
                self.epochs_no_improve += 1

            self.last_epoch = epoch

            latest_checkpoint_data = {
                    "model_state" : self.state_dict(),
                    "optimizer_state" : self.optimizer.state_dict(),
                    "epoch" : epoch,
                    "best_epoch" : self.best_epoch,
                    "best_val_loss" : self.best_val_loss,
                    "input_size" : self.input_size,
                    "class_names" : self.class_names,
                    "mean" : self.mean,
                    "std" : self.std,
                    "epochs_no_improve" : self.epochs_no_improve,
                    "train_losses" : self.train_losses,
                    "val_losses" : self.val_losses,
                    "num_classes" : self.num_classes
                    }

            torch.save(latest_checkpoint_data, latest_checkpoint)

            self.val_losses.append(average_val_loss)

            total_time = time.perf_counter() - total_start

            if self.epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

            if epoch < 10 or epoch % 5 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs}, "
                    f"Train Loss: {average_train_loss:.4f}, "
                    f"Val Loss: {average_val_loss:.4f}, "
                    f"Time: {total_time:.1f}s"
                )

        print(f"Best Val Loss: {self.best_val_loss:.4f} at Epoch {self.best_epoch + 1}")
        print(f"Total training time: {(time.perf_counter() - total_start) / 60:.1f} min")

        return (
            self.train_losses, self.val_losses, self.best_val_loss,
            self.best_epoch, epochs, epoch,
            average_train_loss, average_val_loss
        )

    def load_checkpoint(self, checkpoint):
        checkpoint = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.epochs_no_improve = checkpoint["epochs_no_improve"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.best_epoch = checkpoint["best_epoch"]
        self.last_epoch = checkpoint["epoch"]
        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])
        self.input_size = checkpoint.get("input_size", (3, 224, 224))
        self.class_names = checkpoint.get("class_names", [])
        self.mean = checkpoint.get("mean", [])
        self.std = checkpoint.get("std", [])        
        self.num_classes = checkpoint.get("num_classes", 37)

        print("Saved epoch:", checkpoint["epoch"] + 1)
        print("Saved best validation loss:", checkpoint["best_val_loss"])
        print("Saved best epoch:", checkpoint["best_epoch"] + 1)

        self.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])