import multiprocessing
from data.rotate_mnist import get_rotated_mnist_domains
from data.portraits import get_portraits_domains
from data.covertype import get_covertype_domains
from data.color_mnist import get_color_mnist_domains
from data.evis import get_evis_domains


def get_dataset(opt, domains_num=None):

    print(f'Use dataset: "{opt.dataset}"')
    if opt.print_level > 1:
        print("Loading...")

    if domains_num is None:
        domains_num = opt.n_domains

    lock = multiprocessing.Lock()
    with lock:
        if opt.dataset == "mnist":
            d_tr, d_te = get_rotated_mnist_domains(opt, domains_num, force_reload=False)
        elif opt.dataset == "color_mnist":
            d_tr, d_te = get_color_mnist_domains(opt, domains_num, force_reload=False)
        elif opt.dataset == "portraits":
            d_tr, d_te = get_portraits_domains(opt, domains_num, target_size=(32, 32))
        elif opt.dataset == "evis":
            d_tr, d_te = get_evis_domains(opt, domains_num, target_size=(32, 32))
        elif opt.dataset == "covertype":
            d_tr, d_te = get_covertype_domains(opt, domains_num)
        elif opt.dataset == None:
            raise ValueError("Dataset haven't been specified.")
        else:
            raise ValueError("Dataset not supported.")

    if opt.print_level > 1:
        print("Len of train domains: ", [len(d) for d in d_tr])

    if opt.if_same_dataset:
        d_te = d_tr

    return d_tr, d_te
