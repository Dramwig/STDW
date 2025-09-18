import torch
import os
import math
import csv
from torchvision import transforms
from torchvision import datasets
from matplotlib import pyplot as plt
from PIL import Image
import numpy as np
from tqdm import tqdm
from .base_dataset import BaseDataset  # Ensure this module is correctly referenced


def load_evis_datasets_by_year(opt, target_size=(64, 64)):
    """
    Loads the Evis dataset organized by year, processes each year's data, and saves each as a separate .pt file.

    Args:
        opt: An options object containing configuration parameters.
             - opt.dataset_dir: Directory where the Evis dataset is stored.
             - opt.print_level: Verbosity level for logging.
        target_size (tuple): Desired image size (width, height).

    Returns:
        dict: A dictionary mapping year to its corresponding BaseDataset.
    """
    years = [str(year) for year in range(2009, 2021)]  # 2009 to 2020 inclusive

    evis_dir = os.path.join(opt.dataset_dir, "evis")
    file_name = f"all_evis_datasets_{target_size[0]}x{target_size[1]}.pt"
    all_datasets_file_path = os.path.join(evis_dir, file_name)
    if os.path.exists(all_datasets_file_path):
        try:
            datasets_by_year = torch.load(all_datasets_file_path)
            return datasets_by_year
        except Exception as e:
            pass
    datasets_by_year = {}

    # Process each year separately
    for year in years:
        csv_path = os.path.join(evis_dir, year, "data_split_by_year.csv")
        if not os.path.exists(csv_path):
            print(f"CSV file not found for year {year}: {csv_path}")
            continue

        dataset = []
        with open(csv_path, "r", newline="", encoding="utf-8") as csvfile:
            reader = csv.reader(csvfile)
            header = next(reader, None)  # Skip header if present
            for row in tqdm(reader, desc=f"Processing {year} data"):
                if len(row) < 3:
                    if opt.print_level >= 3:
                        print(f"Invalid row in {csv_path}: {row}")
                    continue
                img_rel_path = row[1].strip()
                label_str = row[2].strip()
                img_path = os.path.join(evis_dir, year, img_rel_path)
                if not (
                    img_path.lower().endswith(".jpg")
                    or img_path.lower().endswith(".png")
                    or img_path.lower().endswith(".bmp")
                ):
                    if opt.print_level >= 3:
                        print(f"Unsupported file format: {img_path}")
                    continue  # Skip unsupported file formats
                if not os.path.exists(img_path):
                    if opt.print_level >= 3:
                        print(f"Image file does not exist: {img_path}")
                    continue  # Skip missing files
                try:
                    img = Image.open(img_path).convert("RGB").resize(target_size)
                except Exception as e:
                    print(f"Error loading image {img_path}: {e}")
                    continue  # Skip corrupted images
                img_array = np.array(img) / 255.0  # Normalize to [0, 1]
                if img_array.ndim == 2:  # Grayscale image
                    img_array = np.expand_dims(img_array, axis=2)
                img_array_transposed = np.transpose(
                    img_array, (2, 0, 1)
                )  # Convert to (C, H, W)
                img_tensor = torch.from_numpy(img_array_transposed).float()
                label_idx = int(label_str)
                dataset.append((img_tensor, label_idx))

        if not dataset:
            print(f"No valid data found for year {year}. Skipping...")
            continue

        # Wrap the data in BaseDataset
        dataset = BaseDataset(dataset)
        if opt.print_level >= 2:
            print(f"Evis Dataset for {year} length:", len(dataset))

        datasets_by_year[year] = dataset

    # Save the entire dictionary of datasets
    torch.save(datasets_by_year, all_datasets_file_path)
    if opt.print_level >= 2:
        print(f"Saved all Evis datasets to {all_datasets_file_path}")
    if opt.print_level >= 3:
        show_evis_domains_by_year(opt, datasets_by_year)
    return datasets_by_year


def get_evis_domains(opt, domains_num=12, target_size=(64, 64)):

    datasets_by_year = load_evis_datasets_by_year(opt, target_size)
    # n2idx = {
    #     2: [2009, 2020],
    #     3: [2009, 2014, 2020],
    #     4: [2009, 2012, 2016, 2020],
    #     5: [2009, 2011, 2014, 2017, 2020],
    #     6: [2009, 2011, 2013, 2015, 2017, 2020],
    #     7: [2009, 2010, 2012, 2014, 2016, 2018, 2020],
    #     8: [2009, 2010, 2011, 2012, 2014, 2016, 2018, 2020],
    #     9: [2009, 2010, 2011, 2012, 2013, 2014, 2016, 2018, 2020],
    #     10: [2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2018, 2020],
    #     11: [2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2020],
    #     12: [2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020],
    # }
    n2idx = {
        2: [2009, 2010],
        3: [2009, 2010, 2011],
        4: [2009, 2010, 2011, 2012],
        5: [2009, 2010, 2011, 2012, 2013],
        6: [2009, 2010, 2011, 2012, 2013, 2014],
        7: [2009, 2010, 2011, 2012, 2013, 2014, 2015],
        12: [2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020],
    }
    domains_train_datasets = []
    for i, year in enumerate(n2idx[domains_num]):
        domains_train_datasets.append(datasets_by_year[str(year)])
        if opt.print_level >= 3:
            print(
                f"Domain {i} use {year} year has {len(domains_train_datasets[-1])} images."
            )
    domains_test_datasets = domains_train_datasets
    return domains_train_datasets, domains_test_datasets


def show_evis_domains_by_year(opt, datasets_by_year, sample_per_year=1):
    """
    Visualizes sample images from each year's dataset.

    Args:
        opt: An options object containing configuration parameters.
             - opt.print_level: Verbosity level for logging.
        datasets_by_year (dict): Dictionary mapping year to its BaseDataset.
        sample_per_year (int): Number of samples to display per year.
    """
    num_years = len(datasets_by_year)
    if num_years == 0:
        print("No datasets available to display.")
        return

    ncols = 5
    nrows = math.ceil(num_years / ncols)
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 5 * nrows))
    axs = axs.flatten()  # Flatten in case of multiple rows

    for idx, (year, dataset) in enumerate(sorted(datasets_by_year.items())):
        for sample_idx in range(sample_per_year):
            if sample_idx >= len(dataset):
                break
            img_tensor, label_idx = dataset[sample_idx]
            img_tensor = img_tensor.permute(1, 2, 0)
            ax = axs[idx]
            ax.imshow(img_tensor)
            ax.axis("off")
            ax.set_title(f"Year: {year}\nLabel: {label_idx}")
    # Hide any unused subplots
    for j in range(num_years, len(axs)):
        axs[j].axis("off")
    plt.tight_layout()
    plt.show()
