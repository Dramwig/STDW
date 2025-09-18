import multiprocessing
from .image_classifier import CovClassifier
from .image_classifier2 import ImageClassifier2
from .attribute_classifier import AttClassifier
from .gradual_model import GradualModel


def print_model(opt, model, type=None):
    if opt.print_level > 2:
        print("------------- Model -------------")
        print(f"Use {type} model: {model.name()}")
        print(model)
        print("-------------- End --------------")
    elif opt.print_level > 1:
        print(f"Use {type} model: {model.name()}")


def get_model(opt):
    dataset_models = {
        "mnist": {
            "ori": lambda: CovClassifier(opt, [1, 28, 28], 10, "cov3"),
            "cov": lambda: CovClassifier(opt, [1, 28, 28], 10, opt.c_model),
            "res": lambda: ImageClassifier2(opt, [1, 28, 28], 10, opt.c_model),
            "vgg": lambda: ImageClassifier2(opt, [1, 28, 28], 10, opt.c_model),
        },
        "color_mnist": {
            "ori": lambda: CovClassifier(opt, [1, 28, 28], 10, "cov3"),
            "cov": lambda: CovClassifier(opt, [1, 28, 28], 10, opt.c_model),
            "res": lambda: ImageClassifier2(opt, [1, 28, 28], 10, opt.c_model),
            "vgg": lambda: ImageClassifier2(opt, [1, 28, 28], 10, opt.c_model),
        },
        "portraits": {
            "ori": lambda: CovClassifier(opt, [3, 32, 32], 2, "cov3"),
            "cov": lambda: CovClassifier(opt, [3, 32, 32], 2, opt.c_model),
            "res": lambda: ImageClassifier2(opt, [3, 32, 32], 2, opt.c_model),
            "vgg": lambda: ImageClassifier2(opt, [3, 32, 32], 2, opt.c_model),
        },
        "covertype": {
            "ori": lambda: AttClassifier(opt, 54, 7),
            "att": lambda: AttClassifier(opt, 54, 7),
        },
    }

    if opt.dataset not in dataset_models:
        raise ValueError(f"Dataset {opt.dataset} not supported.")
    model_dict = dataset_models[opt.dataset]
    if opt.c_model[:3] not in model_dict:
        raise ValueError(
            f"Model {opt.c_model} not supported for dataset {opt.dataset}."
        )
    model = model_dict[opt.c_model[:3]]()

    print_model(opt, model, type=f"{opt.c_model.capitalize()}")
    return model


def get_gradual_model(opt, encoder, decoder):
    gradual_model = GradualModel(opt, encoder, decoder)

    print_model(opt, gradual_model)

    return gradual_model
