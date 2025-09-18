import torch
import os
import torchvision
import math
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import Dataset, DataLoader, random_split
from matplotlib import pyplot as plt
from PIL import Image
from .base_dataset import BaseDataset
import copy


class RotatedDataset(BaseDataset):
    def name(self):
        return "RotatedDataset"

    def __init__(self, dataset, degree=0, haveRotation=False):
        self.degree = degree
        self.haveRotation = haveRotation
        super().__init__(dataset)

    def _preprocess_dataset(self):
        if not self.haveRotation:
            print(f"Preprocessing the {self.dataset_name} {self.name()}...")
            rotated_data = []
            transform = self._get_transform(self.degree)
            for i in range(len(self.dataset)):
                img, target = self.dataset[i]
                img = transforms.ToPILImage()(img)
                img = transform(img)
                rotated_data.append((img, target))
                self.input.append(img)  # in super class, used for get_input_data
                self.label.append(target)  # in super class, used for get_target_data
            self.haveRotation = True
            self.dataset = rotated_data
            print("Preprocessing complete.")

    def _get_transform(self, degree):
        if isinstance(degree, (int, float)):  # if degrees is a single angle
            transform = transforms.Compose(
                [
                    transforms.RandomRotation(degrees=(degree, degree)),
                    transforms.ToTensor(),
                ]
            )
        elif (
            isinstance(degree, (tuple, list)) and len(degree) == 2
        ):  # if degrees is a range of angles
            transform = transforms.Compose(
                [transforms.RandomRotation(degrees=degree), transforms.ToTensor()]
            )
        else:
            raise ValueError(
                "Degrees must be an integer, float, or a tuple/list of two integers/floats."
            )
        return transform


def load_mnist_dataset(opt):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # [0, 255] to [0.0, 1.0]
            transforms.Normalize((0,), (1,)),
        ]
    )
    # load the dataset
    train_dataset = datasets.MNIST(
        root=opt.dataset_dir + "/mnist", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=opt.dataset_dir + "/mnist", train=False, download=True, transform=transform
    )
    if opt.print_level > 2:
        print("Train dataset size: ", len(train_dataset))
        print("Test dataset size: ", len(test_dataset))
        print("Image shape: ", train_dataset[0][0].shape)
    return train_dataset, test_dataset


def split_dataset(opt, dataset, num_splits):
    total_length = len(dataset)
    lengths = [
        total_length // num_splits
    ] * num_splits  # split the dataset into num_splits parts
    for i in range(total_length % num_splits):
        lengths[i] += 1

    sub_datasets = random_split(dataset, lengths)  # random split the dataset
    if opt.print_level >= 2:
        for i, sub_dataset in enumerate(sub_datasets):
            print(f"Sub-dataset {i} size: {len(sub_dataset)}")
    return sub_datasets


def copy_dataset(opt, dataset, num_splits):
    sub_datasets = []
    for i in range(num_splits):
        sub_dataset = copy.deepcopy(dataset)
        sub_dataset.__class__.__name__ = f"SubDataset{i}_mnist"
        sub_datasets.append(sub_dataset)
    if opt.print_level >= 2:
        for i, sub_dataset in enumerate(sub_datasets):
            print(f"Sub-dataset {i} size: {len(sub_dataset)}")
    return sub_datasets


def get_rotated_mnist_domains(
    opt, domains_num=6, max_rotate_degree=45, force_reload=False
):
    domains_train_datasets = [None] * domains_num
    domains_test_datasets = [None] * domains_num

    count = 0
    for i in range(100):
        file_path_train = os.path.join(
            opt.dataset_dir, f"mnist/rotated_mnist_train{i}.pt"
        )
        if os.path.exists(file_path_train):
            count += 1
        else:
            break

    if not force_reload and count == domains_num:
        for i in range(domains_num):
            file_path_train = os.path.join(
                opt.dataset_dir, f"mnist/rotated_mnist_train{i}.pt"
            )
            file_path_test = os.path.join(
                opt.dataset_dir, f"mnist/rotated_mnist_test{i}.pt"
            )
            if os.path.exists(file_path_train) and os.path.exists(file_path_test):
                domains_train_datasets[i] = BaseDataset(torch.load(file_path_train))
                domains_test_datasets[i] = BaseDataset(torch.load(file_path_test))
            else:
                break
        if all(domains_train_datasets) and all(
            domains_test_datasets
        ):  # if all datasets are loaded
            if opt.print_level > 2:
                print("All domains datasets have been loaded.")
            return domains_train_datasets, domains_test_datasets
    else:
        for i in range(count):  # remove the existing files
            file_path_train = os.path.join(
                opt.dataset_dir, f"mnist/rotated_mnist_train{i}.pt"
            )
            file_path_test = os.path.join(
                opt.dataset_dir, f"mnist/rotated_mnist_test{i}.pt"
            )
            if os.path.exists(file_path_train):
                os.remove(file_path_train)
            if os.path.exists(file_path_test):
                os.remove(file_path_test)

    print("--------- Process Data ----------")
    train_dataset, test_dataset = load_mnist_dataset(opt)
    # sub_train_datasets = split_dataset(opt, train_dataset, domains_num)
    sub_train_datasets = copy_dataset(opt, train_dataset, domains_num)
    for i, sub_dataset in enumerate(sub_train_datasets):
        degree = max_rotate_degree / (domains_num - 1) * i
        sub_dataset.__class__.__name__ = f"SubDataset{i}_train_mnist_rotate{degree:.2f}"
        rotated_sub_dataset = RotatedDataset(sub_dataset, degree=degree)
        domains_train_datasets[i] = rotated_sub_dataset
        # Save the rotated sub-dataset
        file_path = os.path.join(opt.dataset_dir, f"mnist/rotated_mnist_train{i}.pt")
        torch.save(rotated_sub_dataset, file_path)
    if opt.print_level >= 3:
        show_rotated_mnist_domains(opt, domains_train_datasets)

    sub_test_datasets = copy_dataset(opt, test_dataset, domains_num)
    for i, sub_dataset in enumerate(sub_test_datasets):
        degree = max_rotate_degree / (domains_num - 1) * i
        sub_dataset.__class__.__name__ = f"SubDataset{i}_test_mnist_rotate{degree:.2f}"
        rotated_sub_dataset = RotatedDataset(sub_dataset, degree=degree)
        domains_test_datasets[i] = rotated_sub_dataset
        # Save the rotated sub-dataset
        file_path = os.path.join(opt.dataset_dir, f"mnist/rotated_mnist_test{i}.pt")
        torch.save(rotated_sub_dataset, file_path)
    if opt.print_level >= 3:
        show_rotated_mnist_domains(opt, domains_test_datasets)

    print("-------------- End --------------")

    return domains_train_datasets, domains_test_datasets


def show_rotated_mnist_domains(opt, domains_datasets):
    # set the number of columns and rows
    ncols = 3
    nrows = math.ceil(len(domains_datasets) / ncols)
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 8))
    for i, sub_dataset in enumerate(domains_datasets):
        row = i // ncols
        col = i % ncols
        img, target = sub_dataset[0]  # get the first image and label
        print(max(img.numpy().flatten()), min(img.numpy().flatten()))
        deg = sub_dataset.degrees
        # display the image
        axs[row, col].imshow(
            img.squeeze(), cmap="gray"
        )  # use squeeze to remove the channel dimension
        axs[row, col].axis("off")  # turn off axis
        axs[row, col].set_title(f"Label: {target}, Degree: {deg:.2f}")
    plt.tight_layout()
    plt.show()
    print("Image shape: ", img.shape)
