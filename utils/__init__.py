# -*- coding: utf-8 -*-
import torch
import numpy as np
import random
from tqdm import tqdm
from data.base_dataset import DataFrameDataset
from torch.utils.data import DataLoader
import os
from .timer import get_current_time


def set_random_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set random seeds and, optionally, enforce deterministic algorithms in PyTorch.

    Args:
        seed: The seed to use for all random generators.
        deterministic: If True, set PyTorch and CuDNN to deterministic modes.
                       Turn this off if you need the best training performance
                       and are okay with slight randomness.
    """

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        # PyTorch 1.8+ has torch.use_deterministic_algorithms
        # which throws an error if an operation isn't deterministic.
        try:
            torch.use_deterministic_algorithms(True)
        except AttributeError:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id: int):
    """
    Example function for PyTorch DataLoader workers to ensure reproducibility
    across multiple subprocesses.
    """
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_encoded_dataset(opt, encoder, dataset):
    loader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True)
    encoder = encoder.to(opt.device)
    encoder.eval()
    latent, labels = [], []
    with torch.no_grad():
        for data, label in tqdm(loader, desc="Encoding data"):
            data = data.to(opt.device, dtype=torch.float32)
            encoded = encoder(data).cpu()
            latent.append(encoded)
            labels.append(label)
    latent = torch.cat(latent)
    labels = torch.cat(labels)
    encoded_dataset = DataFrameDataset(latent.float().cpu().detach(), labels)
    torch.cuda.empty_cache()
    return encoded_dataset


def log_str(opt, message):
    message = f"[{get_current_time()}] {message}"
    log_dir = opt.log_dir
    log_file = os.path.join(log_dir, "log.txt")
    os.makedirs(log_dir, exist_ok=True)
    with open(log_file, "a") as f:
        f.write(message + "\n")


def print_cuda_memory():
    if torch.cuda.is_available():
        free_memory, total_memory = torch.cuda.mem_get_info()
        print(
            f"CUDA Free/Total memory: {free_memory / (1024**2):.2f}/{total_memory / (1024**2):.2f} MB"
        )
        return free_memory
    return None


def merge_datasets(dataset1, dataset2):
    assert isinstance(
        dataset1, DataFrameDataset
    ), "dataset1 is not an instance of DataFrameDataset"
    assert isinstance(
        dataset2, DataFrameDataset
    ), "dataset2 is not an instance of DataFrameDataset"

    merged_x = torch.cat([dataset1.input, dataset2.input], dim=0)
    if isinstance(dataset1.label, torch.Tensor) and isinstance(
        dataset2.label, torch.Tensor
    ):
        merged_y = torch.cat([dataset1.label, dataset2.label], dim=0)
    elif isinstance(dataset1.label, list) and isinstance(dataset2.label, list):
        merged_y = dataset1.label + dataset2.label
    else:
        raise TypeError("dataset1.label and dataset2.label must be of the same type")
    return DataFrameDataset(merged_x, merged_y, transform=None)
