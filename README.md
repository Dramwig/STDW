# STDW

This repository is the official implementation of STDW.

**TL;DR:** The paper introduces a dynamic self-training method for gradual domain adaptation that effectively transfers knowledge across domains.

## Environment Setup

```bash
conda create -n torch python=3.9
conda activate torch
conda install pytorch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 pytorch-cuda=12.1 -c pytorch -c nvidia
conda install tqdm matplotlib pandas scikit-learn
pip install POT # for GOAT
```

## 🛠️ Usage

Data set placement:

- Download the **Portraits** dataset from [here](https://shiry.ttic.edu/projects/yearbooks/yearbooks.html) and put pictures in the `data/portraits/F/` and `data/portraits/M/` folders.
- Download the **Covertype** dataset from [here](https://archive.ics.uci.edu/dataset/31/covertype) and place it in `data/covertype/covertype.data.gz`.
- **MNIST** will be automatically downloaded by the code.

Optional: Pre-train source domain classifiers to ensure reproducibility

```bash
python pre_train.py --gpu_ids 0 # Pre-train the classifier on the source domain
```

Train the model by running commands like the following:

```bash
python main_stdw.py --dataset mnist --gpu_ids 0 # Run the GOAT model
python main_gan.py --dataset mnist --gpu_ids 0 # Run the FlowGTA model
```

<!-- ## Citation

If you find our work helpful for your research, please consider giving a citation:

```
@inproceedings{xie2025smartclip,
  title={SmartCLIP: Modular Vision-language Alignment with Identification Guarantees},
  author={Xie, Shaoan and Lingjing, Lingjing and Zheng, Yujia and Yao, Yu and Tang, Zeyu and Xing, Eric P and Chen, Guangyi and Zhang, Kun},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={29780--29790},
  year={2025}
}
``` -->

## Recommendation for Testing

If you plan to modify or extend our method, we **highly recommend** using the project [FlowLine: Automated tool for running Python programs in a streamlined manner](https://github.com/Dramwig/FlowLine) for all testing. 

## Acknowledgments

Our code is inspired by [DLOW](https://github.com/ETHRuiGong/DLOW) & [GOAT](https://github.com/uiuctml/GOAT).

