import json
from pathlib import Path

import cv2
import torch
from scipy import io as mat_io
from skimage import io
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from .auto_augment import ImageNetAutoAugment
import numpy as np

from base import BaseDataLoader
from utils.reproducibility import seed_worker


# class CarsDataset(Dataset):
#     """
#         Cars Dataset
#     """
#     def __init__(self, mode, data_dir, metas, resize_width, resize_height, limit):

#         self.data_dir = data_dir
#         self.data = []
#         self.target = []

#         self.to_tensor = transforms.ToTensor()
#         self.mode = mode
#         self.resize_width = resize_width
#         self.resize_height = resize_height

#         if not isinstance(metas, str):
#             raise Exception("Train metas must be string location !")
#         labels_meta = mat_io.loadmat(metas)

#         for idx, img_ in enumerate(labels_meta['annotations'][0]):
#             if limit:
#                 if idx > limit:
#                     break

#             # self.data.append(img_resized)
#             self.data.append(data_dir + img_[5][0])
#             # if self.mode == 'train':
#             self.target.append(img_[4][0][0])

#         if self.mode == "train":
#             print("Load-up dataset with Auto Augment")
#             self.train_transform = transforms.Compose([
#                 ImageNetAutoAugment(),
#                 transforms.ToTensor(),
#                 transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
#             ])
#         self.val_or_test_transform = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
#         ])

#     def __getitem__(self, idx):
#         image = io.imread(self.data[idx])

#         if len(image.shape) == 2:  # this is gray image
#             image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

#         img_resized = cv2.resize(image, (self.resize_width, self.resize_height), interpolation=cv2.INTER_CUBIC)
#         if self.mode == 'train':
#             return self.train_transform(img_resized), torch.tensor(self.target[idx]-1, dtype=torch.long)
#         elif self.mode == 'val' or self.mode == 'test':
#             return self.val_or_test_transform(img_resized), torch.tensor(self.target[idx] - 1, dtype=torch.long)

#     def __len__(self):
#         return len(self.data)


# class CarsDataLoader(BaseDataLoader):
#     """
#     Cars data loading
#     """
#     def __init__(self, mode, data_dir, metas, batch_size, resize_width,
#                  resize_height, shuffle=True, validation_split=0.0,
#                  num_workers=1, limit=None):

#         self.dataset = CarsDataset(mode, data_dir, metas, resize_width, resize_height, limit)

#         super(CarsDataLoader, self).__init__(self.dataset, batch_size, shuffle,
#                                              validation_split, num_workers)


class RandomGaussianNoise:
    def __init__(self, probability=0.15, standard_deviation=0.01):
        self.probability = probability
        self.standard_deviation = standard_deviation

    def __call__(self, tensor):
        if torch.rand(()) < self.probability:
            noise = torch.randn_like(tensor) * self.standard_deviation
            return (tensor + noise).clamp(0.0, 1.0)
        return tensor


def build_training_transform(augmentation, normalize):
    """Create the selected training augmentation pipeline."""
    policies = {
        "none": [],
        "geometric": [
            transforms.RandomAffine(
                degrees=10,
                translate=(0.05, 0.05),
                scale=(0.90, 1.10),
                fill=0,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
        ],
        "photometric": [
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
                hue=0.02,
            ),
        ],
        "combined": [
            transforms.RandomAffine(
                degrees=10,
                translate=(0.05, 0.05),
                scale=(0.90, 1.10),
                fill=0,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
                hue=0.02,
            ),
            transforms.ToTensor(),
            RandomGaussianNoise(probability=0.15, standard_deviation=0.01),
            normalize,
        ],
        "randaugment": [
            transforms.RandAugment(num_ops=2, magnitude=7),
        ],
    }
    if augmentation not in policies:
        raise ValueError(
            f"Unsupported augmentation policy {augmentation!r}; "
            f"choose from {sorted(policies)}."
        )

    transforms_list = policies[augmentation]
    if augmentation != "combined":
        transforms_list = [
            *transforms_list,
            transforms.ToTensor(),
            normalize,
        ]
    return transforms.Compose(transforms_list)


class ImageClassificationDataLoader(DataLoader):
    """Load preprocessed class-folder image splits created by data_analysis.ipynb."""

    def __init__(
        self,
        mode,
        data_dir,
        batch_size,
        shuffle=False,
        validation_split=0.0,
        num_workers=0,
        weighted_sampling=False,
        seed=42,
        augmentation="combined",
    ):
        if mode not in {"train", "validation", "test"}:
            raise ValueError(
                "ImageClassificationDataLoader mode must be train, validation, or test."
            )

        self.data_dir = Path(data_dir)
        normalization_path = self.data_dir / "normalization.json"
        if not normalization_path.is_file():
            raise FileNotFoundError(
                f"Missing normalization statistics: {normalization_path}. "
                "Run all preprocessing cells in data_processing/data_analysis.ipynb first."
            )
        with normalization_path.open("r", encoding="utf-8") as file:
            normalization = json.load(file)

        mean = normalization.get("mean")
        std = normalization.get("std")
        if (
            not isinstance(mean, list)
            or not isinstance(std, list)
            or len(mean) != 3
            or len(std) != 3
            or any(value <= 0 for value in std)
        ):
            raise ValueError(f"Invalid three-channel normalization values in {normalization_path}.")

        normalize = transforms.Normalize(mean=mean, std=std)
        self.augmentation = augmentation
        self.train_transform = build_training_transform(augmentation, normalize)
        self.evaluation_transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])

        split_path = self.data_dir / mode
        if not split_path.is_dir():
            raise FileNotFoundError(f"Dataset split directory does not exist: {split_path}")

        split_classes = {}
        for split_name in ("train", "test", "validation"):
            class_path = self.data_dir / split_name
            if not class_path.is_dir():
                raise FileNotFoundError(
                    f"Dataset split directory does not exist: {class_path}"
                )
            split_classes[split_name] = sorted(
                path.name for path in class_path.iterdir() if path.is_dir()
            )
        expected_classes = split_classes["train"]
        if len(expected_classes) < 2:
            raise ValueError(
                f"Expected at least two class folders under {self.data_dir / 'train'}; "
                f"found {expected_classes}."
            )
        for split_name, classes in split_classes.items():
            if classes != expected_classes:
                raise ValueError(
                    f"Class folders differ in the {split_name} split: "
                    f"{classes} != {expected_classes}"
                )

        transform = self.train_transform if mode == "train" else self.evaluation_transform
        self.dataset = ImageFolder(split_path, transform=transform)
        if self.dataset.classes != expected_classes:
            raise ValueError(
                f"Invalid class folders under {split_path}: {self.dataset.classes}"
            )
        class_counts = np.bincount(
            self.dataset.targets, minlength=len(self.dataset.classes)
        )
        if np.any(class_counts == 0):
            raise ValueError(
                f"Every class folder must contain images in the {mode} split: "
                f"{self.dataset.classes}"
            )

        self.validation_dataset = None
        if mode == "train":
            validation_path = self.data_dir / "validation"
            if not validation_path.is_dir():
                raise FileNotFoundError(f"Validation split directory does not exist: {validation_path}")
            self.validation_dataset = ImageFolder(
                validation_path,
                transform=self.evaluation_transform,
            )
            validation_counts = np.bincount(
                self.validation_dataset.targets,
                minlength=len(self.validation_dataset.classes),
            )
            if np.any(validation_counts == 0):
                raise ValueError(
                    "Every class folder must contain images in the validation split: "
                    f"{self.validation_dataset.classes}"
                )
        self.n_samples = len(self.dataset)
        self.batch_idx = 0
        self.validation_split = validation_split
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.seed = seed
        self.class_to_idx = self.dataset.class_to_idx
        loader_generator = torch.Generator().manual_seed(seed)
        sampler = None
        if mode == "train" and weighted_sampling:
            sample_weights = [1.0 / class_counts[target] for target in self.dataset.targets]
            sampler = WeightedRandomSampler(
                weights=torch.DoubleTensor(sample_weights),
                num_samples=len(sample_weights),
                replacement=True,
                generator=torch.Generator().manual_seed(seed + 1),
            )

        super().__init__(
            self.dataset,
            batch_size=batch_size,
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )

    def split_validation(self):
        if self.validation_dataset is None:
            return None
        return DataLoader(
            self.validation_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(self.seed + 2),
        )
