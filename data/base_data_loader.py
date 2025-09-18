from typing import Any
import torch.utils.data
from data import get_dataset
from utils import worker_init_fn


class BaseDataLoader:
    def __init__(self):
        pass

    def name(self):
        return "BaseDataLoader"

    def load_data():
        return None


class DatasetDataLoader:
    def __init__(self, opt, dataset=None):
        super(DatasetDataLoader, self).__init__()
        self.opt = opt
        self.batch_size = opt.batch_size
        if dataset is None:
            self.dataset = get_dataset(opt)
            if self.opt.print_level >= 2:
                print(f"DatasetDataLoader: {len(self.dataset)} samples")
        else:
            self.dataset = dataset
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=opt.batch_size,
            shuffle=opt.if_shuffle,
            num_workers=int(opt.nThreads),
            worker_init_fn=worker_init_fn,
        )

    def name(self):
        return "DatasetDataLoader"

    def load_data(self):
        return self

    def __len__(self):
        return len(self.dataloader)
        # return min(len(self.dataset), self.opt.max_dataset_size)

    def __iter__(self):
        for i, data in enumerate(self.dataloader):
            if i * self.opt.batch_size >= self.opt.max_dataset_size:
                break
            yield data
