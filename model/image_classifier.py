import torch
import copy
import math
import torch.nn as nn
from .base_model import Encoder, Decoder, EncoderDecoder


class CNNEncoder(Encoder):
    def name(self):
        return self.__class__.__name__ + "_conv" + str(self.num_layers)

    def __init__(self, opt, input_shape, num_layers):
        channel_num = 32 if num_layers > 0 else input_shape[0]
        super().__init__(
            opt, input_shape, [channel_num * input_shape[1] * input_shape[2]]
        )
        self.num_layers = num_layers
        layers = [] if num_layers > 0 else [nn.Identity()]
        in_channels = input_shape[0]
        for _ in range(num_layers):
            layers.extend([nn.Conv2d(in_channels, 32, 3, padding="same"), nn.ReLU()])
            in_channels = 32
        layers.append(nn.Flatten())
        self.netCNN = nn.Sequential(*layers)

    def forward(self, x):
        x = x.to(torch.float32)
        return self.netCNN(x)


class MLPDecoder(Decoder):
    def __init__(self, opt, input_shape, output_num, hidden_dim=1024):
        super().__init__(opt, input_shape, output_num)
        num_features = math.prod(input_shape)
        self.netMLP = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            # BatchNorm1d does not work with batch_size=1
            (nn.BatchNorm1d(hidden_dim) if opt.batch_size != 1 else nn.Identity()),
            nn.Linear(hidden_dim, output_num),
        )

    def forward(self, x):
        x = x.to(torch.float32)
        return self.netMLP(x)

    def __deepcopy__(self, memo):
        new_instance = type(self)(
            self.opt, self.input_shape, self.output_shape[-1], hidden_dim=1024
        )
        new_instance.load_state_dict(copy.deepcopy(self.state_dict()))
        new_instance.input_shape = copy.deepcopy(self.input_shape)
        new_instance.output_shape = copy.deepcopy(self.output_shape)
        return new_instance


class CovClassifier(EncoderDecoder):
    def name(self):
        return self.type.title() + "Classifier"

    def __init__(self, opt, input_shape, output_num, type, hidden_dim=1024):
        self.type = type if type != "cov" else "cov3"
        num_layers = int(self.type[3:])
        encoder = CNNEncoder(opt, input_shape, num_layers)
        decoder = MLPDecoder(opt, encoder.output_shape, output_num, hidden_dim)
        super().__init__(opt, encoder, decoder)
