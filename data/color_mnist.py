import torch
import os
import torchvision
import math
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
from PIL import Image
from .base_dataset import BaseDataset
import copy
from .rotate_mnist import copy_dataset


class ColorShiftDataset(BaseDataset):
    def name(self):
        return "ColorShiftDataset"

    def __init__(self, dataset, shift=0, haveShift=False):
        self.shift = shift
        self.haveShift = haveShift
        super().__init__(dataset)

    def _preprocess_dataset(self):
        if not self.haveShift:
            print(f"Preprocessing the {self.dataset_name} {self.name()}...")
            shift_data = []
            for i in range(len(self.dataset)):
                img, target = self.dataset[i]
                img = self.shift_color_images(img)
                shift_data.append((img, target))
                self.input.append(img)  # in super class, used for get_input_data
                self.label.append(target)  # in super class, used for get_target_data
            self.haveShift = True
            self.dataset = shift_data
            print("Preprocessing complete.")

    def shift_color_images(self, img):
        if isinstance(img, Image.Image):
            img = transforms.ToTensor()(img)
        shifted_img = img + self.shift
        return shifted_img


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


def get_color_mnist_domains(opt, domains_num=6, max_shift=1, force_reload=False):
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
                opt.dataset_dir, f"mnist/color_mnist_train{i}.pt"
            )
            file_path_test = os.path.join(
                opt.dataset_dir, f"mnist/color_mnist_test{i}.pt"
            )
            if os.path.exists(file_path_train) and os.path.exists(file_path_test):
                domains_train_datasets[i] = BaseDataset(
                    torch.load(file_path_train)
                )  # need use BaseDataset's function get_input_data
                domains_test_datasets[i] = BaseDataset(torch.load(file_path_test))
            else:
                break
        if all(domains_train_datasets) and all(
            domains_test_datasets
        ):  # if all datasets are loaded
            if opt.print_level >= 2:
                print("All domains datasets have been loaded.")
            return domains_train_datasets, domains_test_datasets
    else:
        for i in range(count):  # remove the existing files
            file_path_train = os.path.join(
                opt.dataset_dir, f"mnist/color_mnist_train{i}.pt"
            )
            file_path_test = os.path.join(
                opt.dataset_dir, f"mnist/color_mnist_test{i}.pt"
            )
            if os.path.exists(file_path_train):
                os.remove(file_path_train)
            if os.path.exists(file_path_test):
                os.remove(file_path_test)

    print("--------- Process Data ----------")
    train_dataset, test_dataset = load_mnist_dataset(opt)
    sub_train_datasets = copy_dataset(opt, train_dataset, domains_num)
    for i, sub_dataset in enumerate(sub_train_datasets):
        shift = max_shift / (domains_num - 1) * i
        sub_dataset.__class__.__name__ = f"SubDataset{i}_train_mnist_shift{shift:.2f}"
        color_sub_dataset = ColorShiftDataset(sub_dataset, shift=shift)
        domains_train_datasets[i] = color_sub_dataset
        # Save the color sub-dataset
        file_path = os.path.join(opt.dataset_dir, f"mnist/color_mnist_train{i}.pt")
        torch.save(color_sub_dataset, file_path)
    if opt.print_level >= 3:
        show_color_mnist_domains(opt, domains_train_datasets)

    sub_test_datasets = copy_dataset(opt, test_dataset, domains_num)
    for i, sub_dataset in enumerate(sub_test_datasets):
        shift = max_shift / (domains_num - 1) * i
        sub_dataset.__class__.__name__ = f"SubDataset{i}_test_mnist_shift{shift:.2f}"
        color_sub_dataset = ColorShiftDataset(sub_dataset, shift=shift)
        domains_test_datasets[i] = color_sub_dataset
        # Save the color sub-dataset
        file_path = os.path.join(opt.dataset_dir, f"mnist/color_mnist_test{i}.pt")
        torch.save(color_sub_dataset, file_path)
    if opt.print_level >= 3:
        show_color_mnist_domains(opt, domains_test_datasets)

    print("-------------- End --------------")

    return domains_train_datasets, domains_test_datasets


def show_color_mnist_domains(opt, domains_datasets):
    # set the number of columns and rows
    ncols = 3
    nrows = math.ceil(len(domains_datasets) / ncols)
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 8))
    for i, sub_dataset in enumerate(domains_datasets):
        row = i // ncols
        col = i % ncols
        img, target = sub_dataset[0]  # get the first image and label
        shift = sub_dataset.shift
        img_np = img.squeeze().numpy()
        # display the image
        axs[row, col].imshow(
            img_np, cmap="gray", vmin=img_np.min(), vmax=img_np.max()
        )  # use squeeze to remove the channel dimension
        axs[row, col].axis("off")  # turn off axis
        axs[row, col].set_title(f"Label: {target}, shift: {shift:.2f}")
    plt.tight_layout()
    plt.show()
    print("Image shape: ", img.shape)
