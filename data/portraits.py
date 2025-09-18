import torch
import os
import math
from torchvision import transforms
from torchvision import datasets
from matplotlib import pyplot as plt
from PIL import Image
import numpy as np
from tqdm import tqdm
from .base_dataset import BaseDataset


def load_portraits_dataset(opt, target_size=(32, 32)):
    dataset_file_path = os.path.join(
        opt.dataset_dir, f"portraits/portraits_{target_size[0]}x{target_size[1]}.pt"
    )
    if os.path.exists(dataset_file_path):
        try:
            dataset = torch.load(dataset_file_path)
            if opt.print_level >= 2:
                print("Loading portraits dataset from", dataset_file_path)
            return dataset
        except Exception as e:
            print(e)
    dataset = []
    for subdir in ["F", "M"]:
        data_dir = opt.dataset_dir + "/portraits/" + subdir
        filenames = os.listdir(data_dir)
        for filename in tqdm(filenames, desc=f"Getting {subdir} data"):
            assert filename.endswith(".jpg") or filename.endswith(
                ".png"
            ), "Unsupported file format"
            img_path = os.path.join(data_dir, filename)
            img = Image.open(img_path).resize(target_size)
            img_array = np.array(img) / 255.0
            img_array_transposed = np.transpose(img_array, (2, 0, 1))
            dataset.append((img_array_transposed, 0 if subdir == "M" else 1, filename))
    dataset.sort(key=lambda x: x[2])
    dataset = [(x[0], x[1]) for x in dataset]
    dataset = BaseDataset(dataset)
    if opt.print_level >= 2:
        print("Dataset length: ", len(dataset))
    torch.save(dataset, dataset_file_path)
    return dataset


def get_portraits_domains(opt, domains_num=9, target_size=(32, 32)):
    # split into a source domain (first 2000 images), 7 intermediate domains (next 14000 images),
    # and a target domain (last 2000 images).

    dataset = load_portraits_dataset(opt, target_size)
    domain_img_num = 2000
    assert (
        len(dataset) >= domain_img_num * domains_num
    ), "Not enough data for the specified number of domains"
    assert domains_num in [2, 3, 4, 5, 6, 9], "Only support 2, 3, 4, 5, 6, 9 domains"
    n2idx = {
        2: [1, 9],
        3: [1, 5, 9],
        4: [1, 4, 6, 9],
        5: [1, 3, 5, 7, 9],
        6: [1, 2, 4, 6, 8, 9],
        9: [1, 2, 3, 4, 5, 6, 7, 8, 9],
    }
    domains_train_datasets = []
    for i in n2idx[domains_num]:
        domains_train_datasets.append(
            BaseDataset(dataset[domain_img_num * (i - 1) : domain_img_num * i])
        )
        if opt.print_level >= 3:
            print(f"Domain {i} has {len(domains_train_datasets[-1])} images.")
    domains_test_datasets = domains_train_datasets
    if opt.print_level >= 3:
        show_portraits_domains(opt, domains_train_datasets)
    return domains_train_datasets, domains_test_datasets


def show_portraits_domains(opt, domains_datasets):
    # set the number of columns and rows
    ncols = 3
    nrows = math.ceil(len(domains_datasets) / ncols)
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 8))
    for i, sub_dataset in enumerate(domains_datasets):
        row = i // ncols
        col = i % ncols
        img, target = sub_dataset[0]  # get the first image and label
        img = img.transpose((1, 2, 0))
        axs[row, col].imshow(img)
        axs[row, col].axis("off")  # turn off axis
        axs[row, col].set_title(f"Label: {target}")
    plt.tight_layout()
    plt.show()
    print("Image shape: ", img.shape)
