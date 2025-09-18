import torch
import torch.nn.functional as F
from torch import autograd
from torch import nn


class Loss:
    def __init__(self, opt, params):
        self.opt = opt
        self.params = params
        self.device = opt.device
        self.flatten = nn.Flatten()

    def set_params(self, params):
        self.params = params

    def pseudo_label_loss(self, Enc, Dec, x_ml, x_mr, e_ml, e_mr, pl):
        def cross_entropy_pseudo(x, e):
            with torch.no_grad():
                probs = Dec(e)
                labels = probs.argmax(dim=1)
                top2 = torch.topk(probs, 2, dim=1)
                confidence = top2.values[:, 0] - top2.values[:, 1]
                alpha = torch.quantile(confidence, self.opt.discard_ratio)
                mask = confidence >= alpha
            if mask.sum() == 0:
                return torch.tensor(0.0, device=self.device)
            output = Dec(Enc(x))
            return F.cross_entropy(output[mask], labels[mask])

        loss_ml = (
            cross_entropy_pseudo(x_ml, e_ml) * (1 - pl)
            if pl < 1
            else torch.tensor(0.0, device=self.device)
        )
        loss_mr = (
            cross_entropy_pseudo(x_mr, e_mr) * pl
            if pl > 0
            else torch.tensor(0.0, device=self.device)
        )
        return loss_ml + loss_mr

    def compute_losses(self):
        pl = self.params["pl"]
        Enc = self.params["Enc"]
        Dec = self.params["Dec"]
        x_ml = self.params["x_ml"]
        x_mr = self.params["x_mr"]

        with torch.no_grad():
            e_ml, e_mr = (
                self.flatten(Enc(x_ml)),
                self.flatten(Enc(x_mr)),
            )

        self.L_C_p = self.pseudo_label_loss(Enc, Dec, x_ml, x_mr, e_ml, e_mr, pl)
        loss = self.L_C_p * self.opt.lambda_pseudo

        self.loss = loss
        return loss
