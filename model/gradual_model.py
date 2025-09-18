# -*- coding: utf-8 -*-
import torch
import torch.optim as optim
import math
import torch.nn as nn
from .base_model import BaseModel
import copy
import warnings
from abc import ABC, abstractmethod
from .losses import Loss


class GradualModel(BaseModel):
    def name(self):
        return "GradualModel"

    def __init__(self, opt, encoder, decoder):
        super(GradualModel, self).__init__(opt)
        self.flatten = nn.Flatten()
        self.net_encoder = encoder  # input ---> embedding
        self.net_decoder = decoder  # embedding ---> output
        self.losses = Loss(opt, None)
        self.reset_optimizers_and_schedulers()

    def optimize_parameters(self, x_ml, x_mr, z, zl, zr):
        self.train()

        assert zl <= z <= zr, " zl <= z <= zr is not satisfied."
        pl = (z - zl) / (zr - zl) if zr != zl else 0.5
        self.pl = pl

        x_ml, x_mr = (
            x_ml.to(torch.float32),
            x_mr.to(torch.float32),
        )
        Enc = lambda x: self.net_encoder(x)
        Dec = lambda e: self.net_decoder(e)
        loss_params = {
            "pl": pl,
            "Enc": Enc,
            "Dec": Dec,
            "x_ml": x_ml,
            "x_mr": x_mr,
        }

        losses = self.losses
        losses.set_params(loss_params)
        loss = losses.compute_losses()
        self.optimize(
            loss, ["encoder", "decoder"] if self.opt.if_train_encoder else ["encoder"]
        )
        return loss

    def optimize(self, loss, model_names):
        def optimizers_zero_grad(model_names):
            for name in model_names:
                optimizer = getattr(self, "optimizer_" + name)
                optimizer.zero_grad()

        def optimizers_step(model_names):
            for name in model_names:
                optimizer = getattr(self, "optimizer_" + name)
                optimizer.step()

        optimizers_zero_grad(model_names)
        if isinstance(loss, torch.Tensor):
            if loss.grad_fn is not None:
                loss.backward()
            else:
                warnings.warn(
                    f"{self.name()} loss has no grad_fn, indicating it's not part of a differentiable computation graph. Skipping backward pass."
                )
        else:
            warnings.warn(f"{self.name()} loss is not a tensor.")
        optimizers_step(model_names)

    def reset_optimizers_and_schedulers(self):
        optim_Adam = lambda model, lr: optim.Adam(
            model.parameters(),
            lr=lr,
            betas=(self.opt.g_beta1, self.opt.g_beta2),
            weight_decay=1e-4,
        )
        if not list(self.net_encoder.parameters()):
            self.virtual_param = nn.Parameter(torch.randn(1))
            self.net_encoder.register_parameter("virtual_param", self.virtual_param)
            warnings.warn(f"{self.name()}'s net_encoder has no parameters.")
        self.optimizer_encoder = optim_Adam(self.net_encoder, self.opt.g_C_lr * 0.1)
        self.optimizer_decoder = optim_Adam(self.net_decoder, self.opt.g_C_lr)

    def predict(self, inputs):
        inputs = inputs.to(torch.float32)
        with torch.no_grad():
            e_t = self.flatten(self.net_encoder(inputs))
            probs = self.net_decoder(e_t)
            return probs.argmax(dim=1)
