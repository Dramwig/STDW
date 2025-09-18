from torch.utils.data import Dataset
from torchvision import datasets, transforms
from torchvision.transforms.functional import to_pil_image
import torch


class BaseDataset(Dataset):
    def name(self):
        return "BaseDataset"

    def __init__(self, dataset=None):
        super(BaseDataset, self).__init__()
        self.dataset = None
        self.input = []
        self.label = []
        if dataset is not None:
            assert isinstance(dataset, Dataset) or all(
                isinstance(x, tuple) and len(x) == 2 for x in dataset
            ), "dataset must be a torch.utils.data.Dataset object or a list of (image, label) tuples."
            self.dataset_name = (
                dataset.__class__.__name__
                if isinstance(dataset, Dataset)
                else "list of tuples"
            )
            self.dataset = dataset
            self._preprocess_dataset()
        else:
            self.dataset_name = "None"

    def _preprocess_dataset(self):
        for i in range(len(self.dataset)):
            x, y = self.dataset[i]
            self.input.append(x)
            self.label.append(y)

    def to(self, device):
        self.input = [
            (
                item.clone().detach().to(device)
                if isinstance(item, torch.Tensor)
                else torch.tensor(item).to(device)
            )
            for item in self.input
        ]
        self.label = (
            self.label.clone().detach().to(device)
            if isinstance(self.label, torch.Tensor)
            else torch.tensor(self.label).to(device)
        )
        return self

    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)

    def get_input_data(self, index=None):
        if index is None:
            return self.input
        return self.input[index]

    def get_target_data(self, index=None):
        if index is None:
            return self.label
        return self.label[index]

    def __getstate__(self):
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


class DataFrameDataset(BaseDataset):
    def __init__(self, x, y, transform=None):
        assert len(x) == len(y), "Input and target must have the same length."
        super().__init__()
        self.input = x
        self.label = y
        self.transform = transform

    def __len__(self):
        return len(self.input)

    def __getitem__(self, idx):
        if self.transform is not None:
            return self.transform(self.input[idx]).float(), self.label[idx]
        return self.input[idx], self.label[idx]


from typing import (
    Generic,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    Dict,
)

T_co = TypeVar("T_co", covariant=True)


class Subset(Dataset[T_co]):
    r"""
    Subset of a dataset at specified indices.

    Args:
        dataset (Dataset): The whole Dataset
        indices (sequence): Indices in the whole set selected for subset
    """

    dataset: Dataset[T_co]
    indices: Sequence[int]

    def __init__(self, dataset: Dataset[T_co], indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = indices

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return self.dataset[[self.indices[i] for i in idx]]
        return self.dataset[self.indices[idx]]

    def __getitems__(self, indices: List[int]) -> List[T_co]:
        # add batched sampling support when parent dataset supports it.
        # see torch.utils.data._utils.fetch._MapDatasetFetcher
        if callable(getattr(self.dataset, "__getitems__", None)):
            return self.dataset.__getitems__([self.indices[idx] for idx in indices])  # type: ignore[attr-defined]
        else:
            return [self.dataset[self.indices[idx]] for idx in indices]

    def __len__(self):
        return len(self.indices)
