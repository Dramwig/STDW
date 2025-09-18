import torch
import os
import math
from torchvision import transforms
from torchvision import datasets
from matplotlib import pyplot as plt
from PIL import Image
from .base_dataset import BaseDataset
import numpy as np
from tqdm import tqdm
from .base_dataset import BaseDataset
import pandas as pd


def load_covertype_dataset(opt, normalize=True):
    dataset_file_path = os.path.join(opt.dataset_dir, f"covertype/covertype.pt")
    if os.path.exists(dataset_file_path):
        try:
            dataset = torch.load(dataset_file_path)
            if opt.print_level >= 2:
                print("Loading covertype dataset from", dataset_file_path)
            return dataset
        except Exception as e:
            print(e)
    data_dir = os.path.join(opt.dataset_dir, f"covertype/covertype.data.gz")
    df = pd.read_csv(data_dir, header=None, compression="gzip")
    data = df.to_numpy()
    xs = data[:, :54]
    if normalize:
        xs = (xs - np.mean(xs, axis=0)) / np.std(xs, axis=0)
    ys = data[:, 54] - 1

    # Keep the first 2 types of crops, these comprise majority of the dataset.
    keep = ys <= 1
    xs = xs[keep]
    ys = ys[keep]

    # Sort by (horizontal) distance to water body.
    dist_to_water = xs[:, 3]
    indices = np.argsort(dist_to_water, axis=0)
    xs = xs[indices]
    ys = ys[indices]

    dataset = []
    for index in range(xs.shape[0]):
        dataset.append((xs[index], ys[index]))
    dataset = BaseDataset(dataset)
    if opt.print_level > 1:
        print(
            f"Covertype Dataset have {len(dataset)} lines, attributes {len(dataset[0][0])}, classes {len(set(ys))}"
        )
    torch.save(dataset, dataset_file_path)
    return dataset


def get_covertype_domains(opt, domains_num=9):
    dataset = load_covertype_dataset(opt)
    domain_img_num = [0, 50000] + [40000] * 10 + [50000]
    n2idx = {
        2: [1, 12],
        3: [1, 8, 12],
        4: [1, 5, 9, 12],
        5: [1, 4, 7, 10, 12],
        6: [1, 4, 6, 8, 10, 12],
        7: [1, 3, 5, 7, 9, 11, 12],
        12: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    }
    domains_train_datasets = []
    for i in n2idx[domains_num]:
        strart = sum(domain_img_num[:i])
        end = strart + domain_img_num[i]
        domains_train_datasets.append(BaseDataset(dataset[strart:end]))
        if opt.print_level > 2:
            print(
                f"Domain {i} has {len(domains_train_datasets[-1])} lines, between {strart} and {end}"
            )
    domains_test_datasets = domains_train_datasets
    return domains_train_datasets, domains_test_datasets
