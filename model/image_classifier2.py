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
from .base_model import (
    Encoder,
    Decoder,
    BaseModel,
    EncoderDecoder,
    Decoder_net,
    Encoder_net,
    EncoderDecoder_net,
    SequentialEncoder,
    SequentialDecoder,
)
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


class feat_bottleneck(Encoder):
    def __init__(self, opt, in_dim, out_dim, type="ori"):
        super().__init__(opt, [in_dim], [out_dim])
        self.bn = nn.BatchNorm1d(out_dim, affine=True)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.5)
        self.bottleneck = nn.Linear(in_dim, out_dim)
        self.bottleneck.apply(init_weights)
        self.type = type

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.bottleneck(x)
        if self.type == "bn":
            x = self.bn(x)
        return x


class feat_classifier(Decoder):
    def __init__(self, opt, in_dim, class_num, type="linear"):
        super().__init__(opt, [in_dim], class_num)
        self.type = type
        if type == "wn":
            self.fc = weightNorm(nn.Linear(in_dim, class_num), name="weight")
            self.fc.apply(init_weights)
        else:
            self.fc = nn.Linear(in_dim, class_num)
            self.fc.apply(init_weights)

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.fc(x)
        return x


class feat_classifier_two(Decoder):
    def __init__(self, opt, class_num, input_dim, bottleneck_dim=256):
        super(feat_classifier_two, self).__init__(opt, [input_dim], class_num)
        self.type = type
        self.fc0 = nn.Linear(input_dim, bottleneck_dim)
        self.fc0.apply(init_weights)
        self.fc1 = nn.Linear(bottleneck_dim, class_num)
        self.fc1.apply(init_weights)

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.fc0(x)
        x = self.fc1(x)
        return x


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


class VGGBase(EncoderDecoder):
    def __init__(self, opt, vgg_name, input_shape, output_class_num, hidden_dim=256):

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

        original_conv1 = model_vgg.features[0]
        new_conv1 = nn.Conv2d(
            in_channels=input_shape[0],
            out_channels=original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias is not None,
        )
        model_vgg.features[0] = new_conv1

        features = list(model_vgg.features.children())
        if input_shape[1] < 32:
            pooling_layers_index = []
            for idx, layer in enumerate(features):
                if isinstance(layer, nn.MaxPool2d):
                    pooling_layers_index.append(idx)
            second_last_pooling_index = pooling_layers_index[-2]
            features = features[: second_last_pooling_index + 1]
        features = nn.Sequential(*features)
        features.add_module("Flatten", nn.Flatten())
        backbone = Encoder_net(opt, features, input_shape, [512])

        netB = feat_bottleneck(opt, 512, hidden_dim)
        netC = feat_classifier(opt, hidden_dim, output_class_num)
        classifier = SequentialDecoder(netB, netC, opt=opt)

        super().__init__(opt, backbone, classifier)


res_dict = {
    "resnet18": models.resnet18,
    "resnet34": models.resnet34,
    "resnet50": models.resnet50,
    "resnet101": models.resnet101,
    "resnet152": models.resnet152,
    "resnext50": models.resnext50_32x4d,
    "resnext101": models.resnext101_32x8d,
}


class ResBase(EncoderDecoder):
    def __init__(self, opt, res_name, input_channels, output_class_num, hidden_dim=256):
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

        conv1 = nn.Conv2d(
            input_channels,
            model_resnet.conv1.out_channels,
            kernel_size=model_resnet.conv1.kernel_size,
            stride=model_resnet.conv1.stride,
            padding=model_resnet.conv1.padding,
            bias=False,
        )
        conv1.weight.data[:, : min(input_channels, 3), :, :] = (
            model_resnet.conv1.weight.data[:, :input_channels, :, :]
        )
        bn1 = model_resnet.bn1
        relu = model_resnet.relu
        maxpool = model_resnet.maxpool
        layer1 = model_resnet.layer1
        layer2 = model_resnet.layer2
        layer3 = model_resnet.layer3
        layer4 = model_resnet.layer4
        avgpool = model_resnet.avgpool

        in_features = model_resnet.fc.in_features
        netB = feat_bottleneck(opt, in_features, hidden_dim)
        netC = feat_classifier(opt, hidden_dim, output_class_num)

        backbone = SequentialEncoder(
            conv1,
            bn1,
            relu,
            maxpool,
            layer1,
            layer2,
            layer3,
            layer4,
            avgpool,
            nn.Flatten(),
            opt=opt,
            input_shape=[input_channels, -1, -1],
            output_shape=[in_features],
        )
        classifier = SequentialDecoder(netB, netC, opt=opt)

        super().__init__(opt, backbone, classifier)


###########################################################


class ImageClassifier2(EncoderDecoder_net):
    def name(self):
        return self.type.title() + "Classifier"

    def __init__(
        self,
        opt,
        input_shape,
        output_class_num,
        type,
    ):
        self.type = type
        self.output_class_num = output_class_num
        if type == "res":
            self.type = "resnet50"
            net = ResBase(opt, "resnet50", input_shape[0], output_class_num)
        elif type == "vgg":
            self.type = "vgg16"
            net = VGGBase(opt, "vgg16", input_shape, output_class_num)
        elif type[0:3] == "res":
            net = ResBase(opt, type, input_shape[0], output_class_num)
        elif type[0:3] == "vgg":
            net = VGGBase(opt, type, input_shape, output_class_num)
        else:
            raise ValueError("Unknown backbone name")

        super().__init__(opt, net)
