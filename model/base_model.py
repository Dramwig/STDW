import os
import torch
import warnings
from collections import OrderedDict
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from .networks import get_scheduler
from abc import ABC, abstractmethod
import copy


class BaseModel(nn.Module):
    def name(self):
        return self.__class__.__name__

    def __init__(self, opt):
        super().__init__()
        self.opt = opt

    def forward(self):
        warnings.warn("forward not implemented")

    def save_model(self, str=None, filename="model.pth"):
        directory = Path(self.opt.checkpoints_dir) / self.name() / self.opt.dataset
        directory.mkdir(parents=True, exist_ok=True)
        if str is not None:
            filename = f"{str}_{filename}"
        full_path = directory / filename
        checkpoint = {
            "model_state_dict": self.state_dict(),
        }
        torch.save(checkpoint, full_path)
        if self.opt.print_level > 1:
            print(f'Model saved to "{full_path}"')

    def load_model(self, str=None, filename="model.pth"):
        directory = Path(self.opt.checkpoints_dir) / self.name() / self.opt.dataset
        directory.mkdir(parents=True, exist_ok=True)
        if str is not None:
            filename = f"{str}_{filename}"
        full_path = directory / filename
        if not full_path.exists():
            raise FileNotFoundError(f"Model file {full_path} does not exist.")
        checkpoint = torch.load(full_path, map_location=self.opt.device)
        self.load_state_dict(checkpoint.get("model_state_dict", {}))
        if self.opt.print_level > 1:
            print(f'Model loaded from "{full_path}"')

    def print_model(self, verbose=False):
        print("------------- Model -------------")
        print(f"Name: {self.name()}")
        for name in self.model_names:
            if isinstance(name, str):
                net = None
                try:
                    net = getattr(self, name)
                except AttributeError:
                    try:
                        net = getattr(self, "net" + name)
                    except AttributeError:
                        print(f"Model {name} not found.")
                        continue
                num_params = 0
                for param in net.parameters():
                    num_params += param.numel()
                if verbose:
                    print(net)
                print(
                    "[Network %s] Total number of parameters : %.3f M"
                    % (name, num_params / 1e6)
                )
        print("-------------- End --------------")

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad


class Encoder(BaseModel, ABC):
    def __init__(self, opt, input_shape, output_shape):
        super().__init__(opt)
        assert (
            len(input_shape) == 3 or len(input_shape) == 1
        ), f"Expected input_shape to be a list or tuple of length 3 or 1, but got {input_shape}."
        self.input_shape = list(input_shape)
        self.output_shape = list(output_shape)

    @abstractmethod
    def forward(self, x):
        pass


class Decoder(Encoder):
    def __init__(self, opt, input_shape, output_num):
        super().__init__(opt, input_shape, [output_num])
        self.output_num = output_num

    def optimize_parameters(self, inputs, labels):
        if not hasattr(self, "optimizers"):
            self.reset_optimizers_and_schedulers()
        self.train()

        outputs = self.forward(inputs)
        loss = F.cross_entropy(outputs, labels)

        self.optimizers[0].zero_grad()
        loss.backward()
        self.optimizers[0].step()
        return loss

    def update_learning_rate(self):
        if not hasattr(self, "schedulers") or not hasattr(self, "optimizers"):
            warnings.warn("No schedulers or optimizers found.")
        for scheduler in self.schedulers:
            scheduler.step()
        if self.opt.print_level > 2:
            lr = self.optimizers[0].param_groups[0]["lr"]
            print("learning rate = %.7f" % lr)

    def reset_optimizers_and_schedulers(self):
        if list(self.parameters()):
            self.optimizers = [
                torch.optim.Adam(
                    self.parameters(),
                    lr=self.opt.c_lr,
                    betas=(self.opt.beta1, 0.999),
                    weight_decay=1e-4,
                )
            ]
            self.schedulers = []
            for optimizer in self.optimizers:
                self.schedulers.append(get_scheduler(optimizer, self.opt))
        else:
            warnings.warn("No parameters found.")

    def test(self, inputs, labels):
        with torch.no_grad():
            outputs = self.forward(inputs)
            loss = F.cross_entropy(outputs, labels)
            return loss.item()

    def predict(self, inputs):
        with torch.no_grad():
            return self.forward(inputs).argmax(dim=1)


class EncoderDecoder(Decoder):
    def __init__(self, opt, encoder, decoder):
        super().__init__(opt, encoder.input_shape, decoder.output_num)
        self.encoder = encoder
        self.decoder = decoder
        assert (
            self.encoder.output_shape == self.decoder.input_shape
        ), f"Encoder output shape {self.encoder.output_shape} must match Decoder input shape {self.decoder.input_shape}."

    def encode(self, x):
        return self.encoder(x)

    def decode(self, x):
        return self.decoder(x)

    def forward(self, x):
        x = x.to(torch.float32)
        return self.decode(self.encode(x))

    def __deepcopy__(self, memo):
        new_model = EncoderDecoder(
            copy.deepcopy(self.opt, memo),
            copy.deepcopy(self.encoder, memo),
            copy.deepcopy(self.decoder, memo),
        )
        memo[id(self)] = new_model
        return new_model


###########################################################


class Encoder_net(Encoder):
    def __init__(self, opt, net, input_shape, output_shape):
        super().__init__(opt, input_shape, output_shape)
        self.net = net

    def forward(self, x):
        x = x.to(torch.float32)
        return self.net(x)


class SequentialEncoder(Encoder):
    def __init__(self, *args, opt, input_shape=None, output_shape=None):
        input_shape = args[0].input_shape if input_shape is None else input_shape
        output_shape = args[-1].output_shape if output_shape is None else output_shape
        super().__init__(opt, input_shape, output_shape)
        self.layers = nn.ModuleList(args)

    def forward(self, x):
        x = x.to(torch.float32)
        for layer in self.layers:
            x = layer(x)
        return x


class Decoder_net(Decoder):
    def __init__(self, opt, net, input_shape, output_num):
        super().__init__(opt, input_shape, output_num)
        self.net = net

    def forward(self, x):
        x = x.to(torch.float32)
        return self.net(x)


class SequentialDecoder(Decoder):
    def __init__(self, *args, opt, input_shape=None, output_num=None):
        input_shape = args[0].input_shape if input_shape is None else input_shape
        output_num = args[-1].output_num if output_num is None else output_num
        super().__init__(opt, input_shape, output_num)
        self.layers = nn.ModuleList(args)

    def forward(self, x):
        x = x.to(torch.float32)
        for layer in self.layers:
            x = layer(x)
        return x


class EncoderDecoder_net(EncoderDecoder):
    def __init__(self, opt, model):
        super().__init__(opt, model.encoder, model.decoder)
