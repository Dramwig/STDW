# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import models
from torch.autograd import Variable
import math
from torch.nn.utils.parametrizations import weight_norm as weightNorm
from collections import OrderedDict
import itertools
import copy
from .base_model import Encoder, Decoder, BaseModel, EncoderDecoder
from .networks import get_scheduler
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    ResNet101_Weights,
    ResNet152_Weights,
    ResNeXt50_32X4D_Weights,
    ResNeXt101_32X8D_Weights,
)
from torchvision.models import (
    VGG11_Weights,
    VGG13_Weights,
    VGG16_Weights,
    VGG19_Weights,
    VGG11_BN_Weights,
    VGG13_BN_Weights,
    VGG16_BN_Weights,
    VGG19_BN_Weights,
)
from .base_model import Decoder


def calc_coeff(iter_num, high=1.0, low=0.0, alpha=10.0, max_iter=10000.0):
    return np.float(
        2.0 * (high - low) / (1.0 + np.exp(-alpha * iter_num / max_iter))
        - (high - low)
        + low
    )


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


vgg_dict = {
    "vgg11": models.vgg11,
    "vgg13": models.vgg13,
    "vgg16": models.vgg16,
    "vgg19": models.vgg19,
    "vgg11bn": models.vgg11_bn,
    "vgg13bn": models.vgg13_bn,
    "vgg16bn": models.vgg16_bn,
    "vgg19bn": models.vgg19_bn,
}


class VGGBase(nn.Module):
    def __init__(self, vgg_name):
        super(VGGBase, self).__init__()
        if vgg_name == "vgg11":
            model_vgg = vgg_dict[vgg_name](weights=VGG11_Weights.DEFAULT)
        elif vgg_name == "vgg13":
            model_vgg = vgg_dict[vgg_name](weights=VGG13_Weights.DEFAULT)
        elif vgg_name == "vgg16":
            model_vgg = vgg_dict[vgg_name](weights=VGG16_Weights.DEFAULT)
        elif vgg_name == "vgg19":
            model_vgg = vgg_dict[vgg_name](weights=VGG19_Weights.DEFAULT)
        elif vgg_name == "vgg11bn":
            model_vgg = vgg_dict[vgg_name](weights=VGG11_BN_Weights.DEFAULT)
        elif vgg_name == "vgg13bn":
            model_vgg = vgg_dict[vgg_name](weights=VGG13_BN_Weights.DEFAULT)
        elif vgg_name == "vgg16bn":
            model_vgg = vgg_dict[vgg_name](weights=VGG16_BN_Weights.DEFAULT)
        elif vgg_name == "vgg19bn":
            model_vgg = vgg_dict[vgg_name](weights=VGG19_BN_Weights.DEFAULT)
        else:
            raise ValueError(f"Unsupported VGG model: {vgg_name}")
        self.features = model_vgg.features
        self.classifier = nn.Sequential()
        for i in range(6):
            self.classifier.add_module("classifier" + str(i), model_vgg.classifier[i])
        self.in_features = model_vgg.classifier[6].in_features
        self.output_shape = (model_vgg.classifier[6].out_features,)

    def forward(self, x):
        assert x.dim() == 4, "Input tensor must be 4-dimensional"
        assert x.size(1) == 3, "Input tensor must have 3 channels"
        # assert x.size(2) == 224 and x.size(3) == 224, "Input tensor must be of size (batch_size, 3, 224, 224)"
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


res_dict = {
    "resnet18": models.resnet18,
    "resnet34": models.resnet34,
    "resnet50": models.resnet50,
    "resnet101": models.resnet101,
    "resnet152": models.resnet152,
    "resnext50": models.resnext50_32x4d,
    "resnext101": models.resnext101_32x8d,
}


class ResBase(nn.Module):
    def __init__(self, res_name, input_channels=3):
        super(ResBase, self).__init__()
        if res_name == "resnet18":
            model_resnet = res_dict[res_name](weights=ResNet18_Weights.DEFAULT)
        elif res_name == "resnet34":
            model_resnet = res_dict[res_name](weights=ResNet34_Weights.DEFAULT)
        elif res_name == "resnet50":
            model_resnet = res_dict[res_name](weights=ResNet50_Weights.DEFAULT)
        elif res_name == "resnet101":
            model_resnet = res_dict[res_name](weights=ResNet101_Weights.DEFAULT)
        elif res_name == "resnet152":
            model_resnet = res_dict[res_name](weights=ResNet152_Weights.DEFAULT)
        elif res_name == "resnext50":
            model_resnet = res_dict[res_name](weights=ResNeXt50_32X4D_Weights.DEFAULT)
        elif res_name == "resnext101":
            model_resnet = res_dict[res_name](weights=ResNeXt101_32X8D_Weights.DEFAULT)
        else:
            raise ValueError(f"Unsupported ResNet model: {res_name}")
        # self.conv1 = model_resnet.conv1
        # Create a new conv1 layer with the desired number of input channels
        self.conv1 = nn.Conv2d(
            input_channels,
            model_resnet.conv1.out_channels,
            kernel_size=model_resnet.conv1.kernel_size,
            stride=model_resnet.conv1.stride,
            padding=model_resnet.conv1.padding,
            bias=False,
        )

        # Copy the first channel of the original conv1 weights to the new conv1 layer
        self.conv1.weight.data[:, : min(input_channels, 3), :, :] = (
            model_resnet.conv1.weight.data[:, :input_channels, :, :]
        )
        self.bn1 = model_resnet.bn1
        self.relu = model_resnet.relu
        self.maxpool = model_resnet.maxpool
        self.layer1 = model_resnet.layer1
        self.layer2 = model_resnet.layer2
        self.layer3 = model_resnet.layer3
        self.layer4 = model_resnet.layer4
        self.avgpool = model_resnet.avgpool
        self.in_features = model_resnet.fc.in_features
        self.output_shape = (model_resnet.fc.in_features,)

    def forward(self, x):
        assert x.dim() == 4, "Input tensor must be 4-dimensional"
        # assert x.size(1) == 3, "Input tensor must have 3 channels"
        # assert x.size(2) == 224 and x.size(3) == 224, "Input tensor must be of size (batch_size, 3, 224, 224)"
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x


class feat_bottleneck(nn.Module):
    def __init__(self, feature_dim, bottleneck_dim=256, type="ori"):
        super(feat_bottleneck, self).__init__()
        self.bn = nn.BatchNorm1d(bottleneck_dim, affine=True)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.5)
        self.bottleneck = nn.Linear(feature_dim, bottleneck_dim)
        self.bottleneck.apply(init_weights)
        self.type = type
        self.input_shape = (feature_dim,)
        self.output_shape = (bottleneck_dim,)

    def forward(self, x):
        x = self.bottleneck(x)
        if self.type == "bn":
            x = self.bn(x)
        return x


class feat_classifier(nn.Module):
    def __init__(self, class_num, bottleneck_dim=256, type="linear"):
        super(feat_classifier, self).__init__()
        self.type = type
        if type == "wn":
            self.fc = weightNorm(nn.Linear(bottleneck_dim, class_num), name="weight")
            self.fc.apply(init_weights)
        else:
            self.fc = nn.Linear(bottleneck_dim, class_num)
            self.fc.apply(init_weights)
        self.input_shape = (bottleneck_dim,)
        self.output_shape = (class_num,)

    def forward(self, x):
        x = self.fc(x)
        return x


class feat_classifier_two(nn.Module):
    def __init__(self, class_num, input_dim, bottleneck_dim=256):
        super(feat_classifier_two, self).__init__()
        self.type = type
        self.fc0 = nn.Linear(input_dim, bottleneck_dim)
        self.fc0.apply(init_weights)
        self.fc1 = nn.Linear(bottleneck_dim, class_num)
        self.fc1.apply(init_weights)
        self.input_shape = (input_dim,)
        self.output_shape = (class_num,)

    def forward(self, x):
        x = self.fc0(x)
        x = self.fc1(x)
        return x


class Res50(nn.Module):
    def __init__(self):
        super(Res50, self).__init__()
        model_resnet = models.resnet50(pretrained=True)
        self.conv1 = model_resnet.conv1
        self.bn1 = model_resnet.bn1
        self.relu = model_resnet.relu
        self.maxpool = model_resnet.maxpool
        self.layer1 = model_resnet.layer1
        self.layer2 = model_resnet.layer2
        self.layer3 = model_resnet.layer3
        self.layer4 = model_resnet.layer4
        self.avgpool = model_resnet.avgpool
        self.in_features = model_resnet.fc.in_features
        self.fc = model_resnet.fc

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        y = self.fc(x)
        return x, y


###########################################################


class SequentialDecoder(Decoder):
    def __init__(self, *args, opt):
        super(SequentialDecoder, self).__init__(opt)
        self.layers = nn.ModuleList(args)
        try:
            self.output_shape = args[-1].output_shape
            self.input_shape = args[0].input_shape
        except Exception as e:
            Warning(f"SequentialDecoder: {e}")

    def forward(self, x):
        x = x.to(torch.float32)
        for layer in self.layers:
            x = layer(x)
        return x


class ImageClassificationModel2(EncoderDecoder):
    def name(self):
        return "ImageClassificationModel2"

    def __init__(
        self,
        opt,
        output_class_num,
        input_channels=3,
        hidden_dim=256,
        encoder_name="res",
    ):
        self.output_class_num = output_class_num
        self.train_style = "normal"  # "normal" or "self_train"
        if encoder_name == "res":
            netF = ResBase(res_name="resnet50", input_channels=input_channels)
        elif encoder_name == "vgg":
            netF = VGGBase(vgg_name="vgg16")
        elif encoder_name[0:3] == "res":
            netF = ResBase(res_name=encoder_name, input_channels=input_channels)
        elif encoder_name[0:3] == "vgg":
            netF = VGGBase(vgg_name=encoder_name)
        else:
            raise ValueError("Unknown encoder name")
        netB = feat_bottleneck(feature_dim=netF.in_features, bottleneck_dim=hidden_dim)
        netC = feat_classifier(class_num=output_class_num, bottleneck_dim=hidden_dim)

        encoder = SequentialDecoder(netF, opt=opt)
        decoder = SequentialDecoder(netB, netC, opt=opt)
        # encoder.output_shape = (netF.in_features,)
        # decoder.input_shape = (netF.in_features,)

        super().__init__(opt, encoder, decoder)

        if self.isTrain:
            self.reset_optimizers_and_schedulers()

    def forward(self, x):
        return self.forward_decoder(self.forward_encoder(x))

    def forward_encoder(self, x):
        x = x.to(torch.float32)
        return self.encoder(x)

    def forward_decoder(self, x):
        return self.decoder(x)

    def optimize_parameters(self, inputs, labels, p=None):
        def loss_cross(y):
            loss = F.cross_entropy(self.outputs, y)
            return loss

        self.train()
        latent = self.forward_encoder(inputs)
        self.outputs = self.forward_decoder(latent)

        loss = loss_cross(labels)
        for optimizer in self.optimizers:
            optimizer.zero_grad()
        loss.backward()
        for optimizer in self.optimizers:
            optimizer.step()
        return loss

    def reset_optimizers_and_schedulers(self):
        if self.train_style == "normal":
            # param_group = []
            # learning_rate = 1e-2
            # momentum = 0.9
            # weight_decay = 1e-3
            # for k, v in self.encoder.named_parameters():
            #     param_group += [{'params': v, 'lr': learning_rate * 0.1, 'momentum': momentum, 'weight_decay': weight_decay}]
            # for k, v in self.decoder.named_parameters():
            #     param_group += [{'params': v, 'lr': learning_rate, 'momentum': momentum, 'weight_decay': weight_decay}]
            # optimizer = torch.optim.SGD(param_group)
            # self.optimizers = [optimizer]
            # self.schedulers = []
            self.optimizers = [
                torch.optim.Adam(
                    self.parameters(),
                    lr=self.opt.c_lr,
                    weight_decay=1e-3,
                ),
            ]
            self.schedulers = []
            for optimizer in self.optimizers:
                self.schedulers.append(get_scheduler(optimizer, self.opt))
        elif self.train_style == "self_train":
            self.optimizers = [
                # torch.optim.Adam(
                #     itertools.chain(self.encoder.parameters()),
                #     lr=self.opt.c_lr * 0.1,
                #     betas=(self.opt.beta1, 0.999),
                #     weight_decay=1e-4,
                # ),
                # torch.optim.Adam(
                #     itertools.chain(self.decoder.parameters()),
                #     lr=self.opt.c_lr,
                #     betas=(self.opt.beta1, 0.999),
                #     weight_decay=1e-4,
                # ),
                torch.optim.Adam(
                    self.parameters(),
                    lr=self.opt.c_lr,
                    weight_decay=1e-3,
                ),
            ]

            self.schedulers = []
            for optimizer in self.optimizers:
                self.schedulers.append(get_scheduler(optimizer, self.opt))
        else:
            raise ValueError(f"Unknown train style: {self.train_style}")

    def set_train_style(self, train_style):
        self.train_style = train_style
        if self.isTrain:
            self.reset_optimizers_and_schedulers()

    def update_learning_rate(self):
        for scheduler in self.schedulers:
            scheduler.step()
        if self.opt.print_level > 2:
            lr = self.optimizers[0].param_groups[0]["lr"]
            print(f"lr({lr})")

    def test(self, inputs, labels):
        with torch.no_grad():
            self.outputs = self.forward(inputs)
            loss = F.cross_entropy(self.outputs, labels)
            return loss.item()

    def predict(self, inputs):
        with torch.no_grad():
            return self.forward(inputs).argmax(dim=1)

    def __deepcopy__(self, memo):
        new_model = type(self)(
            copy.deepcopy(self.opt, memo),
            copy.deepcopy(self.output_class_num, memo),
        )
        new_model.encoder = copy.deepcopy(self.encoder, memo)
        new_model.decoder = copy.deepcopy(self.decoder, memo)
        new_model.set_train_style(self.train_style)
        new_model.reset_optimizers_and_schedulers()
        memo[id(self)] = new_model
        return new_model
