# -*- coding: utf-8 -*-
import itertools
import torch
import numpy as np
from options.train_options import TrainOptions
from utils import set_random_seed, log_str
from data import get_dataset
from tqdm import tqdm
from data.base_data_loader import DatasetDataLoader
import datetime
from pre_train import get_trained_model
from utils import print_cuda_memory
from model import get_gradual_model
from utils.timer import Timer
from utils.csv_logger import LossLogger, AccLogger, GradualAccLogger


def predict(opt, model, testloader, if_print=False, show_progress_bar=True):
    model.eval()
    correct = 0
    if show_progress_bar:
        iter_data = tqdm(testloader, total=len(testloader), desc="Predict", leave=False)
    else:
        iter_data = testloader
    for data in iter_data:
        x, y = data
        x, y = x.to(opt.device), y.to(opt.device)
        prediction = model.predict(x)
        correct += (prediction == y).sum().item()
    if opt.print_level > 0 and if_print:
        print(f"predict Acc: {correct / len(testloader.dataset)}")
    return correct / len(testloader.dataset)


if __name__ == "__main__":
    timer = Timer()
    timer.start()
    opt = TrainOptions().parse()
    set_random_seed(opt.seed)
    domains_train_datasets, domains_test_datasets = get_dataset(opt)
    classification_model = get_trained_model(opt, domains_train_datasets[0], domains_test_datasets[0])

    # G model
    encoder = classification_model.encoder
    decoder = classification_model.decoder
    g_model = get_gradual_model(opt, encoder, decoder)
    print_cuda_memory()
    # dataloader
    domains_train_dataloader = [DatasetDataLoader(opt, dataset) for dataset in domains_train_datasets]
    domains_test_dataloader = [DatasetDataLoader(opt, dataset) for dataset in domains_test_datasets]
    domains_train_cyc = [itertools.cycle(iter(dataloader)) for dataloader in domains_train_dataloader]
    if opt.print_level > 1:
        print("┌" + "─" * 2 + " Pre-Test " + "─" * 2)
        predict(opt, g_model, domains_test_dataloader[0], if_print=True)
        print("└" + "─" * 7)

    # Train
    csvLogger = LossLogger(opt, g_model)
    accLogger = GradualAccLogger(opt)
    print("------------ Train ------------")
    steps = (opt.g_steps + 1) * (opt.n_domains - 1) + 1
    pace = 1 / (steps - 1)
    array = np.arange(pace, 1 + pace, pace)
    array[-1] = 1
    print(f"There are {len(array)} steps in total.")
    prev_mid_l_index = 0
    for z in array:
        domains_num = len(domains_train_datasets)
        mid_l_index = int((domains_num - 1) * z)
        mid_r_index = mid_l_index + 1
        if mid_r_index == domains_num:
            mid_r_index = mid_l_index
            mid_l_index = mid_l_index - 1
        z_ml = mid_l_index / (domains_num - 1)
        z_mr = mid_r_index / (domains_num - 1)

        len_ml = len(domains_train_dataloader[mid_l_index])
        len_mr = len(domains_train_dataloader[mid_r_index])
        max_train_batch = max(len_ml, len_mr)
        epoch = opt.g_epoch
        stop_iter = max_train_batch * epoch

        cycle_ml = domains_train_cyc[mid_l_index]
        cycle_mr = domains_train_cyc[mid_r_index]

        torch.cuda.empty_cache()

        for iter in tqdm(range(1, stop_iter + 1), desc=f"Train (z eq {z:.2f})"):
            x_ml, _ = next(cycle_ml)
            x_ml = x_ml.to(opt.device)
            x_mr, _ = next(cycle_mr)
            x_mr = x_mr.to(opt.device)

            g_model.optimize_parameters(x_ml, x_mr, z, z_ml, z_mr)
            csvLogger.log_loss(z)

            # random shuffle
            if iter % len_ml == 0:
                next(cycle_mr)

        if opt.print_level > 1:
            print("┌" + "─" * 7)
            print(f"Index: {mid_l_index} -> {mid_r_index}, z: {z_ml:.2f} -> {z:.2f} -> {z_mr:.2f}, pl:{g_model.pl:.2f}")
            print("─" * 4)
            ml_train_acc = predict(opt, g_model, domains_train_dataloader[mid_l_index])
            mr_train_acc = predict(opt, g_model, domains_train_dataloader[mid_r_index])
            print(f"Current Test | Mid-left domain acc: {ml_train_acc}, Mid-right domain acc: {mr_train_acc}")
            print("─" * 4)
            acc = predict(opt, g_model, domains_test_dataloader[-1])
            print(f"Target domain acc: {acc}")
            print("└" + "─" * 7)
            accLogger.log_acc(acc)

    print("------------- End -------------")
    csvLogger.close()
    accLogger.close()

    acc = predict(opt, g_model, domains_test_dataloader[-1])
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    # g_model.save_model(str=f"{opt.dataset}_{current_time}_{acc:.4f}")
    log_str(
        opt,
        (
            f"[STDW]\n"
            f'Trained on "{opt.dataset}" with seed:{opt.seed} g_steps:{opt.g_steps} g-epoch:{opt.g_epoch}\n'
            f"discard-ratio:{opt.discard_ratio} g_C_lr:{opt.g_C_lr} lambda_pseudo:{opt.lambda_pseudo} "
            f"enc:{('Y' if opt.if_train_encoder else 'N')} "
            f"shuf:{('Y' if opt.if_shuffle else 'N')} "
            f"tr=te:{('Y' if opt.if_same_dataset else 'N')}\n"
            f"Test accuracy: {acc}\n"
        ),
    )
    timer.stop()
    AccLogger(opt, acc)

"""run the following command in the terminal:
    
    python main_stdw.py --dataset mnist --gpu_ids 1
    python main_stdw.py --dataset color_mnist --gpu_ids 1 
    python main_stdw.py --dataset portraits --gpu_ids 1 
    python main_stdw.py --dataset covertype --gpu_ids 1 

    watch -n -1 nvidia-smi
    gpu.ilisa.team/3
"""


"""
conda activate torch
cd Dev

----
python main_stdw.py  --dataset mnist --gpu_ids 1 --n_domains 2 --g_steps 0 --g_epoch 10 --g_C_lr 0.000002

----
python main_stdw.py  --dataset color_mnist --gpu_ids 7 

----
python main_stdw.py  --dataset portraits --gpu_ids 7 --g_steps 3 --g_epoch 10

----
python main_stdw.py  --dataset covertype --gpu_ids 2


"""
