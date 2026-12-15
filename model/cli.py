
"""Command-line entry point for the Oxford-IIIT Pet classification project.

Examples:
    py -m model.cli --smoke --model petcnn
    py -m model.cli --train --model petcnn --seed 67
    py -m model.cli --evaluate --model petcnn --seed 67 --plot

    py -m model.cli --train --model resnet --seed 67
    py -m model.cli --evaluate --model resnet --seed 67 --plot

    py -m model.cli --train --model resnet_fine_tune --seed 67
    py -m model.cli --evaluate --model resnet_fine_tune --seed 67   --plot
"""

import argparse
import json
import os
import time
import torch
import matplotlib.pyplot as plt


from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Oxford-IIIT Pet Classification"
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Run a short training test (2 epochs)"
    )

    mode.add_argument(
        "--train",
        action="store_true",
        help="Train the selected model"
    )

    mode.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate a saved checkpoint on the validation set"
    )

    mode.add_argument(
    "--test",
    action="store_true",
    help="Evaluate a saved checkpoint on the official test set"
)

    parser.add_argument(
        "--model",
        type=str,
        choices=["petcnn", "resnet", "resnet_fine_tune"],
        default="resnet_fine_tune",
        help="Model architecture to use"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path for evaluation"
    )

    parser.add_argument(
        "--metrics-out",
        type=str,
        default=None,
        help="Save evaluation metrics as JSON"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=67,
        help="Random seed"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Maximum training epochs"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint"
    )

    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Generate and save the confusion matrix during evaluation or testing"
    )

    parser.add_argument(
    "--plot",
    action="store_true",
    help="Generate and save training and validation loss curves during training"
)

    return parser.parse_args(argv)


def get_model_class(model_name):
    if model_name == "petcnn":
        from .train import PetCNN
        return PetCNN

    elif model_name == "resnet":
        from .resnet_frozen_train import ResNet
        return ResNet

    elif model_name == "resnet_fine_tune":
        from .resnet_fine_tune_train import ResNet
        return ResNet

def breed_classification_report(classification_rep):
    breed_class = []

    for breed in classification_rep:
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
    return sorted(breed_class, key=lambda x: x['recall'])[:5]

def get_checkpoint_path(args):
    if args.checkpoint:
        return args.checkpoint

    checkpoint_names = {
        "petcnn": f"checkpoints/best_model_{args.seed}.pth",
        "resnet": f"checkpoints/best_model_resnet_frozen_{args.seed}.pth",
        "resnet_fine_tune": f"checkpoints/best_model_resnet_fine_tune_{args.seed}.pth",
    }

    return checkpoint_names[args.model]


def run_training(args, epochs):
    from .dataloader import load_data_dataloader

    train_loader, val_loader, class_names = load_data_dataloader()

    torch.manual_seed(args.seed)

    ModelClass = get_model_class(args.model)

    if args.model == "petcnn":
        model = ModelClass(class_names=class_names)
    else:
        model = ModelClass()

    model.fit(
        train_loader,
        val_loader,
        epochs=epochs,
        resume_train=args.resume,
        random_state=args.seed
    )

    if args.plot:
        plot_loss_curve(model.train_losses, model.val_losses, args)

    return model


def plot_confusion_matrix(matrix, class_names, args, split):
    os.makedirs("images", exist_ok=True)

    fig, ax = plt.subplots(figsize=(18, 16))

    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center", va="center", fontsize=6
            )

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))

    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)

    ax.set_xlabel("Predicted Breed")
    ax.set_ylabel("Actual Breed")
    ax.set_title(
        f"{args.model.upper()} {split.upper()} Confusion Matrix "
        f"(Seed {args.seed})"
    )

    plt.tight_layout()

    output_path = (
        f"images/{args.model}_{split}_confusion_matrix_{args.seed}.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved to {output_path}")

def plot_loss_curve(train_losses, val_losses, args):
    os.makedirs("images", exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 6))

    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(
        f"{args.model.upper()} Loss Curve (Seed {args.seed})"
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = (
        f"images/{args.model}_loss_curve_{args.seed}.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Loss curve saved to {output_path}")

def load_model_and_checkpoint(args):
    ModelClass = get_model_class(args.model)
    model = ModelClass()

    checkpoint_path = get_checkpoint_path(args)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    class_names = checkpoint.get("class_names")

    if not class_names:
        from .dataloader import load_data_dataloader
        _, _, class_names = load_data_dataloader()

    return model, checkpoint, class_names


def get_predictions(model, loader):
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            outputs = model(x_batch)
            predictions = outputs.argmax(dim=1)

            all_predictions.append(predictions)
            all_labels.append(y_batch)

    all_predictions = torch.cat(all_predictions).numpy()
    all_labels = torch.cat(all_labels).numpy()

    return all_labels, all_predictions


def calculate_metrics(all_labels, all_predictions):
    return {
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
        "samples": len(all_labels)
    }

def measure_cpu_latency(model, val_loader, warmup=10, iterations=100):
    """Measure average CPU inference latency per image in milliseconds."""
    model = model.cpu()
    model.eval()

    images, _ = next(iter(val_loader))
    image = images[:1].cpu()

    with torch.inference_mode():
        # Warm-up runs (not included in timing)
        for _ in range(warmup):
            model(image)

        start_time = time.perf_counter()

        for _ in range(iterations):
            model(image)

        elapsed_time = time.perf_counter() - start_time

    latency_ms = (elapsed_time / iterations) * 1000

    return latency_ms

def run_evaluation(args):
    """Evaluate the selected checkpoint using the validation set."""
    torch.manual_seed(args.seed)

    from .dataloader import load_data_dataloader

    _, val_loader, class_names = load_data_dataloader()

    model, checkpoint, class_names = load_model_and_checkpoint(args)

    latency = measure_cpu_latency(model, val_loader)

    print(f"\nCPU inference latency: {latency:.3f} ms/image")
    
    all_labels, all_predictions = get_predictions(model, val_loader)

    metrics = calculate_metrics(all_labels, all_predictions)

    classification_rep = classification_report(
        all_labels,
        all_predictions,
        labels=range(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    worst_breeds = breed_classification_sort_by_recall(classification_rep)

    metrics["classification_report"] = classification_rep

    print("\nPer-breed test results:")

    for breed in class_names:
        breed_metrics = classification_rep[breed]

        print(
            f"{breed}: "
            f"Precision = {breed_metrics['precision']:.4f}, "
            f"Recall = {breed_metrics['recall']:.4f}, "
            f"F1 = {breed_metrics['f1-score']:.4f}, "
            f"Support = {breed_metrics['support']}"
        )

    print("\n5 Worst Performing Breeds (Recall):")


    for breed in worst_breeds:
        print(
            f"{breed['breed']}: "
            f"Recall = {breed['recall']:.4f}, "
            f"Precision = {breed['precision']:.4f}, "
            f"F1 = {breed['f1-score']:.4f}, "
            f"Support = {breed['support']}"
        )

    if args.matrix:
        matrix = confusion_matrix(
            all_labels,
            all_predictions,
            labels=range(len(class_names))
        )

        plot_confusion_matrix(matrix, class_names, args, "validation")

    return metrics


def run_test(args):
    """Evaluate the selected checkpoint using the official test set."""
    torch.manual_seed(args.seed)

    from .dataloader import load_data_dataloader_test_set

    test_loader = load_data_dataloader_test_set()

    model, checkpoint, class_names = load_model_and_checkpoint(args)

    all_labels, all_predictions = get_predictions(model, test_loader)

    metrics = calculate_metrics(all_labels, all_predictions)

    classification_rep = classification_report(
        all_labels,
        all_predictions,
        labels=range(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    metrics["classification_report"] = classification_rep

    print("\nPer-breed test results:")

    for breed in class_names:
        breed_metrics = classification_rep[breed]

        print(
            f"{breed}: "
            f"Precision = {breed_metrics['precision']:.4f}, "
            f"Recall = {breed_metrics['recall']:.4f}, "
            f"F1 = {breed_metrics['f1-score']:.4f}, "
            f"Support = {breed_metrics['support']}"
        )

    print("\n5 Worst Performing Breeds (Recall):")

    worst_breeds = breed_classification_sort_by_recall(classification_rep)

    for breed in worst_breeds:
        print(
            f"{breed['breed']}: "
            f"Recall = {breed['recall']:.4f}, "
            f"Precision = {breed['precision']:.4f}, "
            f"F1 = {breed['f1-score']:.4f}, "
            f"Support = {breed['support']}"
        )

    if args.matrix:
        matrix = confusion_matrix(
            all_labels,
            all_predictions,
            labels=range(len(class_names))
        )

        plot_confusion_matrix(matrix, class_names, args, "test")

    return metrics



def main(argv=None):
    args = parse_args(argv)

    print(f"Selected model: {args.model}")
    print(f"Selected seed: {args.seed}")

    if args.smoke:
        run_training(args, epochs=2)
        print("Smoke test finished.")

    elif args.train:
        run_training(args, epochs=args.epochs)
        print("Training finished.")

    elif args.evaluate:
        metrics = run_evaluation(args)

        print("\nValidation Results:")

        for name, value in metrics.items():
            print(f"{name}: {value}")

    elif args.test:
        metrics = run_test(args)

        print("\nOfficial Test Set Results:")

        for name, value in metrics.items():
            if name != "classification_report":
                print(f"{name}: {value}")

    if args.evaluate or args.test:
        if args.metrics_out:
            with open(args.metrics_out, "w") as f:
                json.dump(metrics, f, indent=2)

            print(f"Metrics saved to {args.metrics_out}")


if __name__ == "__main__":
    main()
