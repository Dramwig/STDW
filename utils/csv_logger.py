import csv
import os
import pandas as pd
import numpy as np
import functools
import multiprocessing


def check_log(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        if not self.opt.if_log:
            return
        return func(self, *args, **kwargs)

    return wrapper


class LossLogger:
    def __init__(self, opt, model):
        self.opt = opt
        self.model = model
        self.base_file_name = f"{opt.log_dir}/loss_{opt.dataset}_{opt.c_model}"
        self._init_file()

    @check_log
    def _init_file(self):
        self.csv_file_path = self._get_unique_file_path()
        self.csv_file = open(self.csv_file_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(
            [
                "z",
                "L_C_p",
            ]
        )
        self.NAstr = ""
        if self.opt.print_level > 2:
            print(f"Loss logger csv file will be saved in {self.csv_file_path}")

    def _get_unique_file_path(self):
        i = 0
        while True:
            file_path = f"{self.base_file_name}_{i}.csv"
            if not os.path.exists(file_path):
                return file_path
            i += 1

    @check_log
    def log_loss(self, z):
        try:
            model = self.model.losses
        except:
            model = self.model
        row = [
            f"{z:.2f}" if z is not None else self.NAstr,
            getattr(model, 'L_C_p', None).item() if hasattr(model, 'L_C_r') and model.L_C_r is not None else self.NAstr,
        ]
        self.csv_writer.writerow(row)

    @check_log
    def close(self):
        self.csv_file.close()
        if self.opt.print_level > 1:
            print(f'Loss logger csv file saved in "{self.csv_file_path}"')


class GradualAccLogger:
    def __init__(self, opt):
        self.opt = opt
        self.csv_file_path = (
            f"{opt.log_dir}/acc_{opt.dataset}_{opt.n_domains}_{opt.g_steps}.csv"
        )
        self._init_file()

    @check_log
    def _init_file(self):
        opt = self.opt
        if not os.path.exists(self.csv_file_path):
            self.csv_file = open(self.csv_file_path, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(
                ["Model"] + [f"domain{i}" for i in range(opt.g_steps)]
            )
        else:
            self.csv_file = open(self.csv_file_path, "a", newline="")
            self.csv_writer = csv.writer(self.csv_file)
        self.current_row = [f"{opt.name}_{opt.c_model}"]

        if opt.print_level > 2:
            print(f"Accs logger csv file will be saved in {self.csv_file_path}")

    @check_log
    def log_acc(self, acc):
        self.current_row.append(acc)

    @check_log
    def close(self):
        self.csv_writer.writerow(self.current_row)
        self.csv_file.close()
        if self.opt.print_level > 1:
            print(f'Accs logger csv file saved in "{self.csv_file_path}"')


class AccLogger:
    def __init__(self, opt, acc=None):
        self.opt = opt
        self.file_path = f"{opt.log_dir}/results.csv"
        self.lock = multiprocessing.Lock()
        with self.lock:
            self.df = self._load_dataframe()
            if acc is not None:
                self._update(acc)

    def _load_dataframe(self):
        columns = [
            # keys
            "dataset",
            "c_model",
            "n_domains",
            "g_steps",
            # data
            "acc",
            "mean",
            "std",
            "n_runs",
            # opt
            "g_C_lr",
            "g_epoch",
        ]
        try:
            df = pd.read_csv(self.file_path)
            df = df[columns]
            df["acc"] = df["acc"].apply(lambda x: eval(x) if isinstance(x, str) else [])
        except FileNotFoundError:
            df = pd.DataFrame(columns=columns)
        return df

    def _update(self, acc):
        dataset = self.opt.dataset
        c_model = self.opt.c_model
        n_domains = self.opt.n_domains
        g_steps = self.opt.g_steps
        g_C_lr = self.opt.g_C_lr
        g_epoch = self.opt.g_epoch

        existing_row = self.df[
            (self.df["dataset"] == dataset)
            & (self.df["c_model"] == c_model)
            & (self.df["n_domains"] == n_domains)
            & (self.df["g_steps"] == g_steps)
            & (self.df["g_C_lr"] == g_C_lr)
            & (self.df["g_epoch"] == g_epoch)
        ]

        if not existing_row.empty:
            index = existing_row.index[0]
            current_acc_list = self.df.at[index, "acc"]
            current_acc_list.append(acc)
            self.df.at[index, "acc"] = current_acc_list
        else:
            new_row = {
                "dataset": dataset,
                "c_model": c_model,
                "n_domains": n_domains,
                "g_steps": g_steps,
                "g_C_lr": g_C_lr,
                "g_epoch": g_epoch,
                "acc": [acc],
            }
            self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)

        self.df["mean"] = self.df["acc"].apply(lambda x: np.mean(x) if x else np.nan)
        self.df["std"] = self.df["acc"].apply(lambda x: np.std(x) if len(x) > 1 else 0)
        self.df["n_runs"] = self.df["acc"].apply(lambda x: len(x))

        self.df["acc"] = self.df["acc"].apply(lambda x: str(x))
        sorted_df = self.df.sort_values(
            by=[
                "dataset",
                "c_model",
                "n_domains",
                "g_steps",
                "g_C_lr",
                "g_epoch",
            ]
        )
        sorted_df.to_csv(self.file_path, index=False)
