import torch
import datetime
import warnings
from tqdm import tqdm
from options.train_options import TrainOptions
from model import get_model
from data import get_dataset
from data.base_data_loader import DatasetDataLoader
from utils import set_random_seed, log_str, get_encoded_dataset
from utils.plot import plot_curves, feature_visualize


def test(opt, model, testloader, if_print=True):
    model.eval()
    test_loss = 0
    for data in tqdm(testloader, total=len(testloader), desc="Testing", leave=False):
        x, y = data
        x, y = x.to(opt.device), y.to(opt.device)
        loss = model.test(x, y)
        test_loss += loss
    if opt.print_level > 0 and if_print:
        print(f"Test Loss: {test_loss / len(testloader)}")
    return test_loss / len(testloader)


def predict(opt, model, testloader, if_print=True):
    model.eval()
    correct = 0
    for data in tqdm(testloader, total=len(testloader), desc="Predicting", leave=False):
        x, y = data
        x, y = x.to(opt.device), y.to(opt.device)
        prediction = model.predict(x)
        correct += (prediction == y).sum().item()
    if opt.print_level > 0 and if_print:
        print(f"Test Acc: {correct / len(testloader.dataset)}")
    return correct / len(testloader.dataset)


def train(opt, model, train_dataloader, epoch=None):
    model.train()
    train_loss = 0
    for i, data in tqdm(
        enumerate(train_dataloader),
        desc=f"Training epoch {epoch}",
        total=len(train_dataloader),
        leave=True,
    ):
        x, y = data
        x, y = x.to(opt.device), y.to(opt.device)
        train_loss += model.optimize_parameters(x, y).item()
    if opt.print_level > 2:
        print(f"Train Loss: {train_loss / len(train_dataloader)}")


def train_model(opt, model, trainDataset, testDataset, epochs, save_model=True):
    log_acc = []
    log_loss = []
    train_dataloader = DatasetDataLoader(opt, trainDataset)
    test_dataloader = DatasetDataLoader(opt, testDataset)
    model.train()
    for epoch in range(1, epochs + 1):
        torch.cuda.empty_cache()  # clear cache
        train(opt, model, train_dataloader, epoch)
        model.update_learning_rate()
        if (opt.print_level > 0 and epoch % opt.print_freq == 0) or (epoch == epochs):
            print("┌" + "─" * 7)
            # test(opt, model, test_dataloader)
            train_acc = predict(opt, model, train_dataloader, if_print=False)
            test_acc = predict(opt, model, test_dataloader, if_print=False)
            train_loss = test(opt, model, train_dataloader, if_print=False)
            test_loss = test(opt, model, test_dataloader, if_print=False)
            print(
                f"Train Acc: {train_acc}, Test Acc: {test_acc}, Train Loss: {train_loss}, Test Loss: {test_loss}"
            )
            log_acc.append([train_acc, test_acc])
            log_loss.append([train_loss, test_loss])
            print("└" + "─" * 7)
    if opt.if_save_model and save_model:
        model.save_model(str=f"{opt.time}_{epochs}_{test_acc:.3f}")
        model.save_model(str=f"last")
    return train_acc, test_acc, log_acc, log_loss


def get_trained_model_and_log(opt, train_dataset=None, test_dataset=None):
    model = get_model(opt).to(opt.device)
    is_load = False
    log_acc, log_loss = None, None
    if opt.if_load_model:
        try:
            model.load_model("last")
            is_load = True
        except FileNotFoundError:
            print(f"No {model.name()}/{opt.dataset} model found, train from scratch.")
            warnings.warn("[WARN] If you are not pre-trained, we prefer that you run pre-train.py first, in order to reproduce the results of the experiment.")
        except (RuntimeError, ValueError) as e:
            print(f"Failed to load the model due to an error: {e}. Training from scratch.")
    if not is_load and train_dataset is not None:
        test_dataset = train_dataset if test_dataset is None else test_dataset
        print(f"------------ Pre Train ------------")
        train_acc, test_acc, log_acc, log_loss = train_model(
            opt,
            model,
            train_dataset,
            test_dataset,
            epochs=opt.pre_epoch,
        )
        print(f"-------------- End --------------")
        log_str(
            opt,
            f"[Pre-train Classifier]\n"
            f'dataset:"{opt.dataset}", model:"{opt.c_model}", epochs:{opt.pre_epoch}, seed:{opt.seed}, lr:{opt.c_lr}.\n'
            f"Test accuracy: {test_acc}, Train accuracy: {train_acc}",
        )
    elif not is_load:
        raise ValueError(f"train_dataset is None and model is not loaded.")
    return model, log_acc, log_loss


def get_trained_model(opt, train_dataset=None, test_dataset=None):
    model, _, _ = get_trained_model_and_log(opt, train_dataset, test_dataset)
    return model


#######################################################

dict_epoch = {
    "cov": {
        "mnist": 25,
        "portraits": 100,
        "color_mnist": 25,
    },
    "res": {
        "mnist": 11,
        "portraits": 100,
        "color_mnist": 11,
    },
    "vgg": {
        "mnist": 13,
        "portraits": 100,
        "color_mnist": 13,
    },
    "att": {
        "covertype": 200,
    },
}

dict_lr = {
    "cov0": {
        "mnist": 0.00004,
        "portraits": 0.00001,
        "color_mnist": 0.00004,
    },
    "cov": {
        "mnist": 0.00002,
        "portraits": 0.00002,
        "color_mnist": 0.00002,
    },
    "cov5": {
        "portraits": 0.0001,
    },
    "cov6": {
        "portraits": 0.0001,
    },
    "res": {
        "mnist": 0.00002,
        "portraits": 0.00002,
        "color_mnist": 0.00002,
    },
    "vgg": {
        "mnist": 0.00002,
        "portraits": 0.00002,
        "color_mnist": 0.00002,
    },
    "att": {
        "covertype": 0.002,
    },
}

if __name__ == "__main__":
    opt = TrainOptions().parse()
    opt.print_freq = 1
    opt.if_load_model = True
    opt.if_same_dataset = False
    opt.if_save_model = True
    type = opt.c_model

    for dataset in dict_lr[type[:3]].keys():
        set_random_seed(opt.seed)
        opt.dataset = dataset
        opt.pre_epoch = (
            dict_epoch[type][dataset]
            if type in dict_epoch.keys() and dataset in dict_epoch[type].keys()
            else dict_epoch[type[:3]][dataset]
        )
        opt.c_lr = (
            dict_lr[type][dataset]
            if type in dict_lr.keys() and dataset in dict_lr[type].keys()
            else dict_lr[type[:3]][dataset]
        )

        d_tr, d_te = get_dataset(opt)
        mode, log_acc, log_loss = get_trained_model_and_log(opt, d_tr[0], d_te[0])

        for idx, intersets in enumerate(d_tr[:]):
            prediction = predict(
                opt, mode, DatasetDataLoader(opt, d_tr[idx]), if_print=False
            )
            print(f"Adapt to the {idx} domain acc: {prediction:.2f}")

        if log_acc is not None:
            train_acc = [item[0] for item in log_acc]
            test_acc = [item[1] for item in log_acc]
            plot_curves(
                range(1, len(train_acc) + 1, 1),
                train_acc,
                test_acc,
                labels=["train", "test"],
                title=f"Train on {opt.dataset} accuracy curve",
                save_path=f"{opt.log_dir}/{type}_{opt.dataset}/acc.png",
            )
        if log_loss is not None:
            train_loss = [item[0] for item in log_loss]
            test_loss = [item[1] for item in log_loss]
            plot_curves(
                range(1, len(train_loss) + 1, 1),
                train_loss,
                test_loss,
                labels=["train", "test"],
                title=f"Train on {opt.dataset} loss curve",
                save_path=f"{opt.log_dir}/{type}_{opt.dataset}/loss.png",
            )

        for idx, intersets in enumerate(d_tr[:]):
            fearure = get_encoded_dataset(opt, mode.encoder, intersets)
            feature_visualize(
                fearure.input,
                fearure.label,
                "pca",
                save_path=f"{opt.log_dir}/{type}_{opt.dataset}/pca_{idx}.png",
            )
            feature_visualize(
                fearure.input,
                fearure.label,
                "tsne",
                save_path=f"{opt.log_dir}/{type}_{opt.dataset}/tsne_{idx}.png",
            )

"""run the following command in the terminal:
    conda activate torch
    cd Code

    python pre_train.py --gpu_ids 3 --c_model cov --if_save_model True
    python pre_train.py --gpu_ids 3 --c_model res --if_save_model True
    python pre_train.py --gpu_ids 3 --c_model vgg --if_save_model True
    python pre_train.py --gpu_ids 3 --c_model att --if_save_model True
"""

"""
cov mnist 100 98 95 87 71 54
res mnist 97 79 63 58 42 47
vgg mnist 99 98 96 90 75 59 

cov portraits 100 98 97 96 89 75
res portraits 97 69 30 07 10 10
vgg portraits 100 97 97 95 85 73

cov color_mnist 100 85 68 50 37 28
res color_mnist 97 69 30 07 10 10
vgg color_mnist 99 95 86 70 53 28 

att covertype 89 81 77 75 72 69
"""
