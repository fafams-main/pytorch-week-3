
import torch
import os
from sklearn.model_selection import train_test_split
from torch import nn, std
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import json
import argparse
from torchvision import transforms,datasets
from torchvision.models import ResNet18_Weights
from torchvision.models import resnet18



torch.manual_seed(67)




weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

def train_transform():
    preprocessed_mean = preprocess.mean
    preprocessed_std = preprocess.std
    return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),transforms.RandomHorizontalFlip(),transforms.ColorJitter(brightness=0.3,contrast=0.3,saturation=0.3,hue=0.5
),transforms.RandomRotation(10),transforms.ToTensor(),transforms.Normalize(preprocessed_mean, preprocessed_std),transforms.RandomErasing(p=0.3)])

def val_transform():
    return preprocess

def load_data():

    train_data = datasets.OxfordIIITPet(root='data', download=False, split='trainval', transform=train_transform())

    val_data = datasets.OxfordIIITPet(root='data', download=False, split='trainval', transform=val_transform())

    return train_data, val_data

train_data, val_data = load_data()

print(len(train_data))


def split_data(train_data, val_data):
    test_size = 0.20
    random_state = 67

    indices = list(range(len(train_data)))
    labels = train_data._labels

    train_idx, val_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )

    train_subset = Subset(train_data, train_idx)
    val_subset = Subset(val_data, val_idx)

    print("Train/validation disjoint:", set(train_idx).isdisjoint(set(val_idx)))
    print("Train samples:", len(train_idx))
    print("Validation samples:", len(val_idx))

    return train_subset, val_subset, train_idx, val_idx


def save_split_indices(train_idx, val_idx, test_idx, output_path):
    split_indices = {
        "train": train_idx,
        "validation": val_idx,
        "test": test_idx
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(split_indices, file, indent=4)

    print(f"Split indices saved in {output_path}")



def parse_args():
    parser = argparse.ArgumentParser(
        description="Oxford-IIIT Pet dataset utilities"
    )

    parser.add_argument(
        "--split",
        action="store_true",
        help="Generate and save dataset split indices"
    )

    parser.add_argument(
        "--out",
        type=str,
        default="split.json",
        help="Output JSON file for split indices"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.split:
        train_data, val_data = load_data()

        train_subset, val_subset, train_idx, val_idx = split_data(
            train_data, val_data
        )

        test_data = datasets.OxfordIIITPet(
            root="data",
            download=False,
            split="test"
        )

        test_idx = list(range(len(test_data)))

        save_split_indices(
            train_idx,
            val_idx,
            test_idx,
            args.out
        )

        print("Official test samples:", len(test_idx))
    else:
        print("Use --split to generate the dataset split.")


if __name__ == "__main__":
    main()




