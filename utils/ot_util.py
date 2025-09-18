# -*- coding: utf-8 -*-
import ot
import gc
import torch
import numpy as np
import time
import torch.nn as nn
from torch.utils.data import Dataset
from data.base_dataset import DataFrameDataset


class DomainDataset(Dataset):
    def __init__(self, x, weight, transform=None):
        self.input = x.cpu().detach()
        self.label = -1 * torch.ones(len(self.input))
        self.weight = weight
        self.transform = transform

    def __len__(self):
        return len(self.input)

    def __getitem__(self, idx):
        if self.transform is not None:
            return self.transform(self.input[idx]), self.label[idx], self.weight[idx]
        return self.input[idx], self.label[idx], self.weight[idx]


def get_transported_labels(plan, ys, logit=False):
    # plan /= np.sum(plan, 0, keepdims=True)
    ysTemp = ot.utils.label_normalization(np.copy(ys))
    # print(ysTemp)
    # print(f"Unique labels: {np.unique(ysTemp)}")
    classes = np.unique(ysTemp)
    # n = len(classes)
    n = int(classes.max()) + 1
    D1 = np.zeros((n, len(ysTemp)))

    # perform label propagation
    transp = plan

    # set nans to 0
    transp[~np.isfinite(transp)] = 0

    for c in classes:
        D1[int(c), ysTemp == c] = 1

    # compute propagated labels
    transp_ys = np.dot(D1, transp).T

    if logit:
        return transp_ys

    transp_ys = np.argmax(transp_ys, axis=1)

    return transp_ys


def get_conf_idx(logits, confidence_q=0.2):
    confidence = np.amax(logits, axis=1) - np.amin(logits, axis=1)
    alpha = np.quantile(confidence, confidence_q)
    indices = np.argwhere(confidence >= alpha)[:, 0]
    labels = np.argmax(logits, axis=1)

    return labels, indices


def get_OT_plan(
    opt,
    X_S,
    X_T,
    solver="sinkhorn",
    weights_S=None,
    weights_T=None,
    Y_S=None,
    numItermax=1e7,
    entropy_coef=1,
    entry_cutoff=0,
):

    # X_S, X_T = X_S[:5000], X_T[:5000]
    X_S, X_T = X_S, X_T
    n, m = len(X_S), len(X_T)
    a = np.ones(n) / n if weights_S is None else weights_S
    b = np.ones(m) / m if weights_T is None else weights_T
    print(f"{n} source data, {m} target data. ")
    dist_mat_np = ot.dist(X_S, X_T).detach().numpy()
    # print(f'Distance matrix shape: {dist_mat_np.shape}')
    t = time.time()
    if solver == "emd":
        plan = ot.emd(a, b, dist_mat_np, numItermax=int(numItermax))
    elif solver == "sinkhorn":
        plan = ot.sinkhorn(
            a,
            b,
            dist_mat_np,
            reg=entropy_coef,
            numItermax=int(numItermax),
            stopThr=10e-7,
        )
    elif solver == "lpl1":
        plan = ot.sinkhorn_lpl1_mm(
            a,
            b,
            Y_S,
            dist_mat_np,
            reg=entropy_coef,
            numItermax=int(numItermax),
            stopInnerThr=10e-9,
        )

    if entry_cutoff > 0:
        avg_val = 1 / (n * m)
        print(f"Zero out entries with value < {entry_cutoff}*{avg_val}")
        plan[plan < avg_val * entry_cutoff] = 0

    elapsed = round(time.time() - t, 2)
    print(f"Time for OT calculation: {elapsed}s")
    # plan /= np.sum(plan, 0, keepdims=True)
    # plan[~ np.isfinite(plan)] = 0
    plan = plan * n

    return plan


def pushforward(X_S, X_T, plan, t):
    print(f"Pushforward to t={t}")
    assert 0 <= t <= 1
    nonzero_indices = np.argwhere(plan > 0)
    weights = plan[plan > 0]
    assert len(nonzero_indices) == len(weights)
    x_t = (1 - t) * X_S[nonzero_indices[:, 0]] + t * X_T[nonzero_indices[:, 1]]

    return x_t, weights


def generate_domains(
    opt, n_inter, dataset_s, dataset_t, plan=None, entry_cutoff=0, conf=0
):
    """生成中间领域的数据集，并将数据移动到指定的设备（GPU或CPU）。

    参数：
    - n_inter (int): 生成的中间领域数量。
    - dataset_s (DataFrameDataset): 源领域的数据集。
    - dataset_t (DataFrameDataset): 目标领域的数据集。
    - plan (torch.Tensor, optional): 传输计划。如果为None，将根据源和目标数据集生成。
    - entry_cutoff (float, optional): 传输计划的入口截止值。
    - conf (float, optional): 置信度阈值。
    - device (str, optional): 设备类型，默认为 'cuda'。

    返回：
    - all_datasets (list): 包含所有中间领域和目标领域的数据集列表。
    """
    print("┌───────── Generate ────────┐")
    all_domains = []

    xs = dataset_s.input
    xt = dataset_t.input
    ys = dataset_s.label
    max_len = 5000
    if opt.dataset == "covertype":
        max_len = 10000
    if len(xs) > max_len:
        print(f"Downsample source data to {max_len}")
        xs = xs[:max_len]
        xt = xt[:max_len]
        ys = ys[:max_len]

    if plan is None:
        if len(xs.shape) > 2:
            xs_flat, xt_flat = nn.Flatten()(xs), nn.Flatten()(xt)
            plan = get_OT_plan(
                opt, xs_flat, xt_flat, solver="emd", entry_cutoff=entry_cutoff
            )
        else:
            plan = get_OT_plan(opt, xs, xt, solver="emd", entry_cutoff=entry_cutoff)

    logits_t = get_transported_labels(plan, ys, logit=True)
    yt_hat, conf_idx = get_conf_idx(logits_t, confidence_q=conf)

    xt = xt[conf_idx]
    plan = plan[:, conf_idx]
    yt_hat = yt_hat[conf_idx]

    print(f"Remaining data after confidence filter: {len(conf_idx)}")

    for i in range(1, n_inter + 1):
        x, weights = pushforward(xs, xt, plan, i / (n_inter + 1))
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        domain_dataset = DomainDataset(x, weights)
        all_domains.append(domain_dataset)

    all_domains.append(dataset_t)

    print(f"Total data for each intermediate domain: {len(x)}")

    all_datasets = []
    for domain in all_domains:
        input_cpu = domain.input.cpu()
        label_cpu = domain.label.cpu()
        all_datasets.append(DataFrameDataset(input_cpu.detach(), label_cpu))

        del input_cpu, label_cpu
        gc.collect()
    print("└───────────────────────────┘")
    return all_datasets


def ot_ablation(size, mode):
    ns, nt = size, size
    plan = np.zeros((ns, nt))
    ran = np.arange(ns * nt)
    np.random.shuffle(ran)
    idx = ran[:size]

    for i in idx:
        row = i // nt
        col = i - i // nt * nt
        if mode == "random":
            plan[row, col] = np.random.uniform()
        elif mode == "uniform":
            plan[row, col] = 1

    plan /= np.sum(plan, 1, keepdims=True)
    plan[~np.isfinite(plan)] = 0

    return plan
