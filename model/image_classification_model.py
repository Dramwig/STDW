import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from .base_model import Encoder, Decoder, BaseModel, EncoderDecoder
import itertools
from .networks import get_scheduler
import copy


class CNNEncoder(Encoder):
    def name(self):
        return "CNNEncoder"

    def __init__(self, opt, input_shape):
        super(CNNEncoder, self).__init__(opt)
        self.netCNN = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, 3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding="same"),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.input_shape = input_shape
        # self.output_shape = [32, input_shape[1], input_shape[2]]
        self.output_shape = [32 * input_shape[1] * input_shape[2]]

    def forward(self, x):
        x = x.to(torch.float32)
        return self.netCNN(x)


class MLPDecoder(Decoder):
    def name(self):
        return "MLPDecoder"

    def __init__(self, opt, input_shape, output_class_num, hidden_dim=1024):
        super(MLPDecoder, self).__init__(opt)
        assert (
            len(input_shape) == 3 or len(input_shape) == 1
        ), f"Expected input_shape to be a list or tuple of length 3 or 1, but got {input_shape}."
        assert (
            isinstance(output_class_num, int) and output_class_num > 1
        ), f"Expected output_class_num to be an integer greater than 1, but got {output_class_num}."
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
            nn.Linear(hidden_dim, output_class_num),
        )
        self.input_shape = input_shape
        self.output_shape = [output_class_num]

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
        if self.optimizers is not None:
            new_instance.reset_optimizers_and_schedulers()
        return new_instance


class ImageClassificationModel(EncoderDecoder):
    def name(self):
        return "ImageClassificationModel"

    def __init__(self, opt, input_shape, output_class_num, hidden_dim=1024):
        assert isinstance(
            input_shape, (list, tuple)
        ), "input_shape must be a list or tuple"
        assert len(input_shape) == 3, "input_shape must contain exactly 3 elements"
        assert all(
            isinstance(dim, int) for dim in input_shape
        ), "All elements in input_shape must be integers"

        self.input_shape = torch.Size(input_shape)
        self.output_class_num = output_class_num
        encoder = CNNEncoder(opt, input_shape=input_shape)
        decoder = MLPDecoder(
            opt, encoder.output_shape, output_class_num, hidden_dim=hidden_dim
        )
        super(ImageClassificationModel, self).__init__(opt, encoder, decoder)

        if self.isTrain:
            self.reset_optimizers_and_schedulers()

    def forward(self, x):
        assert (
            x.shape[1:] == self.input_shape
        ), f"Expected input shape {self.input_shape}, but got {x.shape[1:]}"
        x = x.to(torch.float32)
        latent = self.encoder(x)
        return self.decoder(latent)

    def backward(self, y):
        loss = F.cross_entropy(self.outputs, y)
        loss.backward()
        return loss

    def optimize_parameters(self, inputs, labels):
        self.train()
        self.outputs = self.forward(inputs)

        self.optimizers[0].zero_grad()
        loss = self.backward(labels)
        self.optimizers[0].step()
        return loss

    def reset_optimizers_and_schedulers(self):
        self.optimizers = [
            torch.optim.Adam(
                itertools.chain(self.encoder.parameters(), self.decoder.parameters()),
                lr=self.opt.c_lr,
                betas=(self.opt.beta1, 0.999),
                weight_decay=1e-4,
            )
        ]
        self.schedulers = []
        for optimizer in self.optimizers:
            self.schedulers.append(get_scheduler(optimizer, self.opt))

    def test(self, inputs=None, labels=None):
        with torch.no_grad():
            self.outputs = (
                self.forward(inputs) if inputs is not None else self.forward()
            )
            loss = F.cross_entropy(
                self.outputs, labels if labels is not None else self.labels
            )
            return loss.item()

    def predict(self, inputs):
        with torch.no_grad():
            return self.forward(inputs).argmax(dim=1)

    def __deepcopy__(self, memo):
        new_model = type(self)(
            copy.deepcopy(self.opt, memo),
            copy.deepcopy(self.input_shape, memo),
            copy.deepcopy(self.output_class_num, memo),
        )
        new_model.encoder = copy.deepcopy(self.encoder, memo)
        new_model.decoder = copy.deepcopy(self.decoder, memo)
        new_model.reset_optimizers_and_schedulers()
        memo[id(self)] = new_model
        return new_model
