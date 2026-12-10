
"""Command-line entry point for the Oxford-IIIT Pet classification project.

Run from the project root (Pytorch-week-3), e.g.:

    py -m model.cli --smoke
    py -m model.cli --train --seed 67
    py -m model.cli --evaluate --checkpoint best_model_67_Resnet_fine_tune.pth --metrics-out metrics.json
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from .resnet_fine_tune_train import ResNet


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Oxford-IIIT Pet Classification")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run a short training test (2 epochs)")
    mode.add_argument("--train", action="store_true", help="Run full training")
    mode.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint on the test set")

    parser.add_argument("--checkpoint", type=str, default="best_model_67_ResNet_fine_tune.pth", help="Path to the model checkpoint")
    parser.add_argument("--metrics-out", type=str, default=None, help="Path to save evaluation metrics as JSON")
    parser.add_argument("--seed", type=int, default=67, help="Random seed")
    parser.add_argument("--epochs", type=int, default=5, help="Maximum training epochs")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_model_{seed}.pth")

    return parser.parse_args(argv)


def run_training(args, epochs):
    # imported here so the dataloaders are only built when training
    from .dataloader import load_data_dataloader
    train_loader, val_loader = load_data_dataloader()
    torch.manual_seed(args.seed)
    model = ResNet()
    model.fit(train_loader, val_loader, epochs=epochs,
              resume_train=args.resume, random_state=args.seed)
    return model


def run_evaluation(args):
    torch.manual_seed(args.seed)

    from .dataloader import load_data_dataloader_test_set

    model = ResNet()
    checkpoint = torch.load(
        args.checkpoint,
        weights_only=True,
        map_location="cpu"
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    test_loader = load_data_dataloader_test_set()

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

    metrics = {
        "accuracy": accuracy_score(all_labels, all_predictions),
        "recall": recall_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        ),
        "precision": precision_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        ),
        "f1": f1_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        ),
        "test_samples": len(all_labels)
    }

    return metrics


def main(argv=None):
    args = parse_args(argv)
    print(args)

    if args.smoke:
        run_training(args, epochs=2)
        print("Smoke test finished.")
    elif args.train:
        run_training(args, epochs=args.epochs)
    elif args.evaluate:
        metrics = run_evaluation(args)
        for name, value in metrics.items():
            print(f"{name}: {value}")
        if args.metrics_out:
            with open(args.metrics_out, "w") as f:
                json.dump(metrics, f, indent=2)
            print(f"Saved metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
