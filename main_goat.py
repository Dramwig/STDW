# -*- coding: utf-8 -*-
import torch
import copy
import gc
from options.train_options import TrainOptions
from utils import set_random_seed, get_encoded_dataset, log_str
from data import get_dataset
from model import get_model
from data.base_dataset import DataFrameDataset, Subset
from tqdm import tqdm
from data.base_data_loader import DatasetDataLoader
from pre_train import get_trained_model, train_model, predict, test
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # fix the bug of PyTorch and OneDNN
from utils.ot_util import generate_domains

# -----------------------------------------------------


def get_train_lables(opt, model, train_dataset, discard_ratio=0.1):
    train_dataloader = DatasetDataLoader(opt, train_dataset)
    model.eval()
    logits_list = []

    with torch.no_grad():
        for data in tqdm(train_dataloader, desc="Getting labels"):
            x, _ = data
            x = x.to(opt.device, non_blocking=True)
            output = model(x)
            logits_list.append(output.cpu())
    logits = torch.cat(logits_list, dim=0)
    del logits_list
    gc.collect()
    torch.cuda.empty_cache()

    labels = torch.argmax(logits, axis=1)
    top2 = torch.topk(logits, 2, dim=1)
    confidence = top2.values[:, 0] - top2.values[:, 1]  # make better
    alpha = torch.quantile(confidence, discard_ratio)
    indices = torch.nonzero(confidence >= alpha, as_tuple=True)[0]
    return labels, indices


def self_train(opt, model, domains_train_datasets, domains_test_datasets = None, epochs=10, is_gradual_check = True):
    print(f"------------ GDA Train ------------")
    domains_test_datasets = domains_train_datasets if domains_test_datasets is None else domains_test_datasets
    teacher_model = model
    target_dataloader = DatasetDataLoader(opt, domains_test_datasets[-1])
    
    direct_acc = predict(opt, teacher_model, target_dataloader)
    
    print(f"process self-training with {len(domains_train_datasets)} domains")
    for i in range(1, len(domains_train_datasets)): # Skip the source domain
        print(f"┌───────── Train {i} ─────────┐")
        if opt.print_level > 0:
            print("┌" + "─" * 7)
            last_domain_dataloader = DatasetDataLoader(opt, domains_train_datasets[i])
            train_acc = predict(opt, model, last_domain_dataloader, if_print=False)
            print(f"Accuracy of the last domain (label acc): {train_acc}")
            print("└" + "─" * 7)
        train_inputs = domains_train_datasets[i]
        train_lables, choose_indices = get_train_lables(opt, teacher_model, train_inputs, discard_ratio=opt.discard_ratio)
        train_dataset = Subset(DataFrameDataset(train_inputs.get_input_data(), train_lables), choose_indices)
        if opt.print_level > 1:
            print(f"Training on {i}th domain used {len(train_dataset)} samples")
            
        # student_model = copy.deepcopy(teacher_model)
        student_model = teacher_model
        student_model = student_model.to(opt.device)
        student_model.reset_optimizers_and_schedulers()
        if is_gradual_check:
            train_model(opt, student_model, train_dataset, domains_test_datasets[i], epochs=epochs, save_model=False)
        else:
            train_model(opt, student_model, train_dataset, domains_test_datasets[-1], epochs=epochs, save_model=False)
        if opt.print_level > 1:
            print(f"Student model {i} trained. Performance on the target domain:")
            # test(opt, student_model, target_dataloader)
            predict(opt, student_model, target_dataloader)
        
        # teacher_model = copy.deepcopy(student_model)
        teacher_model = student_model
        print("└───────────────────────────┘")
            
    st_acc = predict(opt, teacher_model, target_dataloader)
    print("-------------- End --------------")
    return direct_acc, st_acc

# -----------------------------------------------------


if __name__ == "__main__":
    opt = TrainOptions().parse()
    set_random_seed(opt.seed)
    domains_train_datasets, domains_test_datasets = get_dataset(opt)
    const_model = get_trained_model(
        opt, domains_train_datasets[0], domains_test_datasets[0]
    )

    # Traditional GDA
    model = copy.deepcopy(const_model).to(opt.device)
    direct_acc, st_acc = self_train(
        opt, model, domains_train_datasets, domains_test_datasets, epochs=opt.g_epoch
    )
    print(f"Direct Acc: {direct_acc}, Self-Training Acc: {st_acc}")
    log_str(
        opt,
        f"[Traditional GDA]\n"
        f'Trained on "{opt.dataset}" with discard_ratio:{opt.discard_ratio} .\n'
        f"Direct Acc: {direct_acc}, Self-Training Acc: {st_acc}",
    )

    # GOAT
    model = copy.deepcopy(const_model).to(opt.device)
    print(f"------------ Generate Intermediate domains ------------")
    encoded_train_intersets = []
    for dataset in domains_train_datasets:
        encoded_train_intersets.append(get_encoded_dataset(opt, model.encoder, dataset))
    torch.cuda.empty_cache()
    all_intersets_domains = [encoded_train_intersets[0]]
    generated_domains = 3
    if generated_domains > 0:
        for i in range(len(encoded_train_intersets) - 1):
            all_intersets_domains += generate_domains(
                opt,
                generated_domains,
                encoded_train_intersets[i],
                encoded_train_intersets[i + 1],
            )
    else:
        all_intersets_domains = encoded_train_intersets
    print(f"-------------- End --------------")
    model.decoder.reset_optimizers_and_schedulers()
    _, generated_acc = self_train(
        opt,
        model.decoder,
        all_intersets_domains,
        all_intersets_domains,
        epochs=opt.g_epoch,
        is_gradual_check=False,
    )
    log_str(
        opt,
        f"[GOAT]\n"
        f'Trained on "{opt.dataset}" with generated number {generated_domains} and seed {opt.seed} epoch:{opt.g_epoch}.\n'
        f"Generated and Self-Training Acc: {generated_acc}",
    )

    print(f"Direct Acc: {direct_acc}, GDA Acc: {st_acc}, GOAT Acc: {generated_acc}")

"""run the following command in the terminal:
    python main_goat.py --dataset portraits --pre_epoch 100 --g_epoch 10 --gpu_ids 0 --if_load_model 'False'
    python main_goat.py --dataset color_mnist --pre_epoch 90 --g_epoch 10 --gpu_ids 0 --if_load_model 'False'
    python main_goat.py --dataset mnist --pre_epoch 90 --g_epoch 10 --gpu_ids 0 --if_load_model 'False'
    python main_goat.py --dataset covertype --pre_epoch 150 --g_epoch 10 --gpu_ids 0 --if_load_model 'False'
    
    python main_goat.py --dataset mnist --gpu_ids 0 --model classifier2
    watch -n -1 nvidia-smi
"""
