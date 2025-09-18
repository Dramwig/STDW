import torch
import random
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from mpl_toolkits.mplot3d import Axes3D


def plot_curves(epochs, *data_lists, labels=None, title="Curves", save_path=None):
    if labels is None:
        labels = [f"Curve {i+1}" for i in range(len(data_lists))]

    plt.figure(figsize=(10, 6))
    for acc_list, label in zip(data_lists, labels):
        plt.plot(epochs, acc_list, label=label)

    plt.title(title)
    plt.legend()
    plt.grid(True)

    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
        plt.close()
    else:
        plt.show()


def random_sample(input, label, num_samples=5000):
    np.random.seed(0)
    length = len(input)
    if length <= num_samples:
        return input, label
    random_indexes = np.random.choice(length, num_samples, replace=False)
    new_input = input[random_indexes]
    new_label = label[random_indexes]
    return new_input, new_label


def feature_visualize(
    input,
    label,
    style,
    save_path=None,
    title=None,
):
    if isinstance(input, torch.Tensor):
        input = input.numpy()
    if isinstance(label, torch.Tensor):
        label = label.numpy()
    if isinstance(label, list):
        label = np.array(label)
    input, label = random_sample(input, label)

    if style == "pca":
        model = PCA(n_components=2)
    elif style == "tsne":
        model = TSNE(n_components=2, random_state=0)
    input = model.fit_transform(input)

    outlier_threshold = (3,)
    mean = np.mean(input, axis=0)
    std = np.std(input, axis=0)
    dist_from_mean = np.linalg.norm((input - mean) / std, axis=1)
    inlier_indices = dist_from_mean < outlier_threshold
    input = input[inlier_indices]
    label = label[inlier_indices]

    unique_labels = np.unique(label)
    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(8, 6))
    for i, lbl in enumerate(unique_labels):
        indices = label == lbl
        plt.scatter(
            input[indices, 0],
            input[indices, 1],
            label=f"Class {lbl}",
            color=cmap(i % 10),
            alpha=0.5,
        )
    plt.legend()
    if title is not None:
        plt.title(title)

    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
        plt.close()
    else:
        plt.show()


class Visual:
    def __init__(self, opt, input, type="tsne"):
        self.opt = opt
        self.save_path = f"{opt.log_dir}/{opt.c_model}_{opt.dataset}"
        if type == "pca":
            self.model = PCA(n_components=2)
        elif type == "tsne":
            self.model = TSNE(n_components=2, random_state=0)
        self.model.fit(input)

    def visualize(self, input, label, title=None):
        if isinstance(input, torch.Tensor):
            input = input.numpy()
        if isinstance(label, torch.Tensor):
            label = label.numpy()
        if isinstance(label, list):
            label = np.array(label)

        input = self.model.transform(input)

        unique_labels = np.unique(label)
        cmap = plt.get_cmap("tab10")
        plt.figure(figsize=(8, 6))
        for i, lbl in enumerate(unique_labels):
            indices = label == lbl
            plt.scatter(
                input[indices, 0],
                label[indices, 1],
                label=f"Class {lbl}",
                color=cmap(i % 10),
                alpha=0.5,
            )
        plt.legend()
        if title is not None:
            plt.title(title)

        if self.save_path:
            directory = os.path.dirname(self.save_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)
            plt.savefig(self.save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {self.save_path}")
            plt.close()
        else:
            plt.show()


def feature_visualize3(
    input,
    label,
    style,
    save_path=None,
    title=None,
):
    if isinstance(input, torch.Tensor):
        input = input.numpy()
    if isinstance(label, torch.Tensor):
        label = label.numpy()
    if isinstance(label, list):
        label = np.array(label)
    samples, _ = random_sample(input, label)

    if style == "pca":
        model = PCA(n_components=3)  # Change to 3 components for 3D
    elif style == "tsne":
        model = TSNE(n_components=3, random_state=0)  # Change to 3 components for 3D
    input = model.fit_transform(input)

    # Outlier removal based on distance from mean
    outlier_threshold = (3,)
    mean = np.mean(input, axis=0)
    std = np.std(input, axis=0)
    dist_from_mean = np.linalg.norm((input - mean) / std, axis=1)
    inlier_indices = dist_from_mean < outlier_threshold
    input = input[inlier_indices]
    label = label[inlier_indices]

    # Create the 3D plot
    unique_labels = np.unique(label)
    cmap = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")  # Create 3D axes

    for i, lbl in enumerate(unique_labels):
        indices = label == lbl
        ax.scatter(
            input[indices, 0],
            input[indices, 1],
            input[indices, 2],
            label=f"Class {lbl}",
            color=cmap(i % 10),
            alpha=0.5,
        )

    ax.legend()
    if title is not None:
        ax.set_title(title)

    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
        plt.close()
    else:
        plt.show()
