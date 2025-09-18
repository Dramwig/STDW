import argparse
import os
import torch
from utils import print_cuda_memory


class BaseOptions:
    def __init__(self):
        """Initialize the parser without adding any arguments."""
        self.initialized = False
        self.parser = argparse.ArgumentParser(
            description="GDA plus experiments",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )

    def initialize(self):
        """Add arguments to the parser and mark the object as initialized."""
        self.parser.add_argument('--name', type=str, default='stdw', choices=["stdw", "goat"], help='name of the experiment')
        self.parser.add_argument('--seed', default=0, type=int, help="random seed")
        self.parser.add_argument('--dataset', default="mnist", choices=["mnist", "portraits", "covertype", "color_mnist", "evis"], help="dataset to use")
        self.parser.add_argument('--c_model', type=str, default='ori', help='model to use, like: ori, cov, res, vgg, att, cov3')
        
        self.parser.add_argument('--n_domains', type=int, default=4, help='number of domains, e.g. 2,3,4,5,6')
        self.parser.add_argument('--dataset_dir', type=str, default='data', help='path to the dataset directory')
        self.parser.add_argument('--log_dir', type=str, default='logs', help='logs directory')
        self.parser.add_argument('--checkpoints_dir', type=str, default='checkpoints', help='models are saved here')
        self.parser.add_argument('--print_level', type=int, default=2, choices=[0, 1, 2, 3], help='print level (0: none, 1: minimal, 2: normal, 3: verbose)')
        self.parser.add_argument('--batch_size', type=int, default=1024, help='input batch size')
        self.parser.add_argument('--max_dataset_size', type=int, default=float("inf"), help='Maximum number of samples allowed per dataset. If the dataset directory contains more than max_dataset_size, only a subset is loaded.')
        self.parser.add_argument('--nThreads', default=0, type=int, help='threads for loading data')
        self.parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU')
        self.parser.add_argument('--if_shuffle', type=lambda x: (str(x).lower() == "true"), default=False, help='if shuffle in dataloader')
        self.parser.add_argument('--if_same_dataset', type=lambda x: x.lower() == "true", default=True, help='if textdataset is the same as train')
        
        self.initialized = True

    def parse(self):
        """Parse the arguments and return them."""
        if not self.initialized:
            self.initialize()

        opt = self.parser.parse_args()
        opt.isTrain = self.isTrain  # train or test

        # translate gpu ids to integers
        str_ids = opt.gpu_ids.split(",")
        opt.gpu_ids = []
        for str_id in str_ids:
            id = int(str_id)
            if id >= 0:
                opt.gpu_ids.append(id)

        # set gpu ids
        if len(opt.gpu_ids) > 0:
            torch.cuda.set_device(opt.gpu_ids[0])
        opt.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if opt.print_level > 1:
            print(f"Device: {opt.device}")
            print_cuda_memory()

        args = vars(opt)
        if opt.print_level > 2:
            print("------------ Options ------------")
            for k, v in sorted(args.items()):
                print("%s: %s" % (str(k), str(v)))
            print("-------------- End --------------")

        self.opt = opt
        return self.opt
