import torch
import torch.nn as nn
from .base_model import Encoder, EncoderDecoder, SequentialEncoder
import itertools
import copy
import torch.nn.functional as F
from .networks import get_scheduler
from torch.nn.utils.parametrizations import weight_norm as weightNorm
from .image_classifier2 import feat_bottleneck, feat_classifier


def init_weights(m):
    classname = m.__class__.__name__
    if classname.find("Conv2d") != -1 or classname.find("ConvTranspose2d") != -1:
        nn.init.kaiming_uniform_(m.weight)
        nn.init.zeros_(m.bias)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
    elif classname.find("Linear") != -1:
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


class CovtypeFC(Encoder):
    def __init__(self, opt, input_dim, output_dim, dropout_prob=0.5):
        super().__init__(opt, [input_dim], [output_dim])
        self.input_dim = input_dim
        self.output_shape = (output_dim,)
        self.output_dim = output_dim

        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 256)
        self.fc3 = nn.Linear(256, 512)
        self.fc4 = nn.Linear(512, output_dim)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.ln1 = nn.LayerNorm(128)
        self.ln2 = nn.LayerNorm(256)
        self.ln3 = nn.LayerNorm(512)

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.relu(self.fc1(x))
        x = self.ln1(x)
        x = self.dropout(x)

        x = self.relu(self.fc2(x))
        x = self.ln2(x)
        x = self.dropout(x)

        x = self.relu(self.fc3(x))
        x = self.ln3(x)
        x = self.dropout(x)

        x = self.fc4(x)
        return x


class AttClassifier(EncoderDecoder):
    def __init__(self, opt, input_dim, output_num):
        assert isinstance(
            input_dim, int
        ), "input_shape must be a single integer for MLP input dimension"

        self.input_dim = input_dim
        self.input_shape = (input_dim,)
        self.output_class_num = output_num
        encoder = CovtypeFC(opt, 54, 256)
        tail = feat_bottleneck(opt, 256, 256)
        encoder = SequentialEncoder(encoder, tail, opt=opt)
        decoder = feat_classifier(opt, 256, output_num, type="wn")
        super().__init__(opt, encoder, decoder)
