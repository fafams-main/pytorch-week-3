

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F 
import matplotlib.pyplot as plt
from .data import preprocessed_mean,preprocessed_std
from .dataloader import load_data_dataloader,create_dataloaders
from sklearn.metrics import accuracy_score,recall_score, precision_score, f1_score, confusion_matrix,average_precision_score
import os
import argparse
import time
from pathlib import Path

torch.manual_seed(67)

class PetCNN(nn.Module):
    def __init__(self, num_classes=37,class_names=None):
        super(PetCNN,self).__init__()
        self.num_classes=num_classes
        self.mean = preprocessed_mean
        self.std = preprocessed_std
        self.input_size = (3, 224, 224)
        self.class_names = class_names if class_names is not None else []  
        self.conv1 = nn.Conv2d(3,32,5,bias=False,stride=1,padding=1)
        self.BatchNorm1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(32,32,5,bias=False,padding=1)
        self.BatchNorm2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()

        self.conv3 = nn.Conv2d(32,64,5,bias=False,padding=1)
        self.BatchNorm3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2,2)

        self.conv4 = nn.Conv2d(64,128,5,bias=False,padding=1)
        self.BatchNorm4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2,2)

        self.conv5 = nn.Conv2d(128,256,5,bias=False,padding=1)
        self.BatchNorm5 = nn.BatchNorm2d(256)
        self.relu5 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(2,2)

        self.conv6 = nn.Conv2d(256,256,5,bias=False,padding=1)
        self.BatchNorm6 = nn.BatchNorm2d(256)
        self.relu6 = nn.ReLU()
        self.pool5 = nn.AdaptiveAvgPool2d((1,1))

        self.flat = nn.Flatten()
        self.w1 = nn.Linear(256,128)
        self.relu8 = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)
        self.w2 = nn.Linear(128,37)
        self.loss_function = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.parameters(), lr=1e-3,momentum=0.9,weight_decay=1e-4)
        self.epochs_no_improve = 0
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.last_epoch = -1
        self.train_losses = []
        self.val_losses = []


    def forward(self,x):
        x = self.conv1(x)
        x = self.BatchNorm1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.BatchNorm2(x)
        x = self.relu2(x)

        x = self.conv3(x)
        x = self.BatchNorm3(x)
        x = self.relu3(x)
        x = self.pool2(x)

        x = self.conv4(x)
        x = self.BatchNorm4(x)
        x = self.relu4(x)
        x = self.pool3(x)

        x = self.conv5(x)
        x = self.BatchNorm5(x)
        x = self.relu5(x)
        x = self.pool4(x)

        x = self.conv6(x)
        x = self.BatchNorm6(x)
        x = self.relu6(x)
        x = self.pool5(x)

        x = self.flat(x)
        x = self.w1(x)
        x = self.relu8(x)
        x = self.dropout(x)
        x = self.w2(x)
        return (x)

    def fit(self, train_loader, val_loader, epochs=60,resume_train=False,random_state=67,output_dir="checkpoints"):

        epoch = self.last_epoch + 1
        average_train_loss = self.train_losses[-1] if self.train_losses else None
        average_val_loss = self.val_losses[-1] if self.val_losses else None

        patience = 10

        checkpoint = os.path.join(output_dir, f'best_model_{random_state}.pth')
        latest_checkpoint = os.path.join(output_dir, f'latest_model_{random_state}.pth')
        os.makedirs(output_dir, exist_ok=True)

        if os.path.exists(latest_checkpoint) and resume_train:
            self.load_checkpoint(latest_checkpoint)
            print(f"Resuming training from epoch {self.last_epoch + 1}")

        total_start = time.perf_counter()
        start_epoch = self.last_epoch + 1

        for epoch in range(start_epoch, epochs):
            self.train()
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
                self.val_losses.append(average_val_loss)

                if average_val_loss < self.best_val_loss:

                    self.best_val_loss = average_val_loss
                    self.best_epoch = epoch
                    self.epochs_no_improve = 0

                    checkpoint_data = {
                    "model_state" : self.state_dict(),
                    "optimizer_state" : self.optimizer.state_dict(),
                    "epoch" : epoch,
                    "best_epoch" : self.best_epoch,
                    "best_val_loss" : self.best_val_loss,
                    "epochs_no_improve" : self.epochs_no_improve,
                    "train_losses" : self.train_losses,
                    "val_losses" : self.val_losses,
                    "input_size" : self.input_size,
                    "class_names" : self.class_names,
                    "mean" : self.mean,
                    "std" : self.std,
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
                    }


                torch.save(latest_checkpoint_data, latest_checkpoint)
                
                total_time = time.perf_counter() - total_start
                
            if self.epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

            if epoch < 10 or epoch % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {average_train_loss:.4f}, "
            f"Val Loss: {average_val_loss:.4f}, Time: {total_time:.1f}s")

        print(f"Best Val Loss: {self.best_val_loss:.4f} at Epoch {self.best_epoch+1}")
        print(f"Total training time: {(time.perf_counter() - total_start)/60:.1f} min")
        return self.train_losses, self.val_losses, self.best_val_loss, self.best_epoch, epochs,epoch,average_train_loss, average_val_loss,
                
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

        print("Saved epoch:", checkpoint["epoch"] + 1)
        print("Saved best validation loss:", checkpoint["best_val_loss"])
        print("Saved best epoch:", checkpoint["best_epoch"] + 1)

        self.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])


