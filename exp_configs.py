import numpy as np

from Utils.general_utils import cartesian_exp_group


NUM_WORKERS = 12

OPT_EPOCH = [
    {"name": "sgd", "lr": 1e-4, "momentum": 0.9},
    {"name": "scs", "d2_mode": "constant", "alpha_m": 1e-4, "c_p": 0.2},
    {"name": "sgd", "lr": 1e-3, "momentum": 0.9},
    {"name": "scs", "d2_mode": "constant", "alpha_m": 1e-3, "c_p": 0.2},
    {"name": "sgd", "lr": 1e-2, "momentum": 0.9},
    {"name": "scs", "d2_mode": "constant", "alpha_m": 1e-2, "c_p": 0.2},
    {"name": "sgd", "lr": 0.1, "momentum": 0.9},
    {"name": "scs", "d2_mode": "constant", "alpha_m": 0.1, "c_p": 0.2},

    {"name": "alr_mag", "c_p": 0.2, "max_eta": "warmup", "max_eta_warmup": 0.1},
    {"name": "scs", "d2_mode": "alr_mag", "c_p": 0.2, "c_p_d2": 0.2, "max_eta_d2": 0.1},
    {"name": "alr_mag", "c_p": 0.2, "max_eta": "warmup", "max_eta_warmup": 1},
    {"name": "scs", "d2_mode": "alr_mag", "c_p": 0.2, "c_p_d2": 0.2, "max_eta_d2": 1},
    {"name": "alr_mag", "c_p": 0.2, "max_eta": "warmup", "max_eta_warmup": 10},
    {"name": "scs", "d2_mode": "alr_mag", "c_p": 0.2, "c_p_d2": 0.2, "max_eta_d2": 10},
    {"name": "alr_mag", "c_p": 1, "max_eta": "warmup", "max_eta_warmup": 0.1},
    {"name": "scs", "d2_mode": "alr_mag", "c_p": 0.2, "c_p_d2": 1, "max_eta_d2": 0.1},

    {"name": "mom_sps_max", "beta": 0.9, "c_p": 1},
    {"name": "scs", "d2_mode": "mom_sps_max", "c_p": 0.2, "c_p_d2": 1},
    {"name": "mom_sps_max", "beta": 0.9, "c_p": 0.4},
    {"name": "scs", "d2_mode": "mom_sps_max", "c_p": 0.2, "c_p_d2": 0.4},
    {"name": "mom_sps_max", "beta": 0.9, "c_p": 0.2},
    {"name": "scs", "d2_mode": "mom_sps_max", "c_p": 0.2, "c_p_d2": 0.2},
    {"name": "mom_sps_max", "beta": 0.9, "c_p": 0.1},
    {"name": "scs", "d2_mode": "mom_sps_max", "c_p": 0.2, "c_p_d2": 0.1},


    {"name": "momo", "beta": 0.9, "lr": 0.1},
    {"name": "scs", "d2_mode": "momo", "c_p": 0.2, "lr": 0.1},
    {"name": "momo", "beta": 0.9, "lr": 1},
    {"name": "scs", "d2_mode": "momo", "c_p": 0.2, "lr": 1},
    {"name": "momo", "beta": 0.9, "lr": 10},
    {"name": "scs", "d2_mode": "momo", "c_p": 0.2, "lr": 10},
    {"name": "momo", "beta": 0.9, "lr": 100},
    {"name": "scs", "d2_mode": "momo", "c_p": 0.2, "lr": 100},
    {"name": "momo", "beta": 0.9, "lr": 1000},
    {"name": "scs", "d2_mode": "momo", "c_p": 0.2, "lr": 1000},
    {"name": "momo", "beta": 0.9, "lr": 10000},
    {"name": "scs", "d2_mode": "momo", "c_p": 0.2, "lr": 10000},


    {"name": "am_msgd", "eta": 0.01, "beta_max": 0.9},
    {"name": "scs", "d2_mode": "ammsgd", "c_p": 0.2, "eta": 0.01},
    {"name": "am_msgd", "eta": 0.1, "beta_max": 0.9},
    {"name": "scs", "d2_mode": "ammsgd", "c_p": 0.2, "eta": 0.1},
    {"name": "am_msgd", "eta": 1, "beta_max": 0.9},
    {"name": "scs", "d2_mode": "ammsgd", "c_p": 0.2, "eta": 1},
    {"name": "am_msgd", "eta": 10, "beta_max": 0.9},
    {"name": "scs", "d2_mode": "ammsgd", "c_p": 0.2, "eta": 10}
]

OPT_TIME = [
    {"name": "scs", "d2_mode": "alr_mag", "c_p": 0.2, "c_p_d2": 0.2, "max_eta_d2": 10},
    {"name": "scs", "d2_mode": "momo", "c_p": 0.2, "lr": 100},
    {"name": "adam", "lr": 1e-4},
    {"name": "ponos", "delta": 0.5, "c": 0.5, "c_p": 0.2, "max_eta": 10}
]

OPT_EPOCH_SETTINGS = {
    "loss_func": ["softmax_loss"],
    "acc_func":["softmax_accuracy"],
    "opt": OPT_EPOCH,
    "batch_size": [128],
    "max_epoch": 1,
    "max_time": np.inf,
    "runs": [0, 1, 2]
}

OPT_TIME_SETTINGS = {
    "loss_func": ["softmax_loss"],
    "acc_func":["softmax_accuracy"],
    "opt": OPT_TIME,
    "batch_size": [128],
    "max_epoch": np.inf,
    "runs": [0, 1, 2]
}

PROBLEMS = {

    # EPOCH
    "mnist_mlp_epoch": {"dataset": "mnist",
                        "model": "mlp",
                        **OPT_EPOCH_SETTINGS},

    "fashion_cnn_epoch": {"dataset":"fashion",
                          "model":"cnn",
                          **OPT_EPOCH_SETTINGS},

    "cifar10_resnet_epoch": {"dataset":"cifar10",
                       "model":"resnet34",
                       **OPT_EPOCH_SETTINGS},

    "cifar100_resnet18_bn_epoch": {"dataset": "cifar100",
                                   "model": "resnet18_bn", 
                                   **OPT_EPOCH_SETTINGS},

    "svhn_vit_epoch": {"dataset": "svhn",
                       "model": "vit_b_32",
                       **OPT_EPOCH_SETTINGS},

    "eurosat_vit_epoch": {"dataset": "eurosat",
                          "model": "vit_b_16",
                          **OPT_EPOCH_SETTINGS},

    # TIME
    "mnist_mlp_time": {"dataset": "mnist",
                       "model": "mlp",
                       "max_time": 250,
                       **OPT_TIME_SETTINGS},

    "fashion_cnn_time": {"dataset":"fashion",
                         "model":"cnn",
                         "max_time": 250,
                         **OPT_TIME_SETTINGS},

    "cifar10_resnet_time": {"dataset":"cifar10",
                            "model":"resnet34",
                            "max_time": 25000,
                            **OPT_TIME_SETTINGS},

    "cifar100_resnet18_bn_time": {"dataset": "cifar100",
                                  "model": "resnet18_bn", 
                                  "max_time": 10000,
                                  **OPT_TIME_SETTINGS},

    "svhn_vit_time": {"dataset": "svhn",
                      "model": "vit_b_32",
                      "max_time": 10000,
                      **OPT_TIME_SETTINGS},

    "eurosat_vit_time": {"dataset": "eurosat",
                         "model": "vit_b_16",
                         "max_time": 25000,
                         **OPT_TIME_SETTINGS},
}

EXP_GROUPS = {k: cartesian_exp_group(v) for k, v in PROBLEMS.items()}
