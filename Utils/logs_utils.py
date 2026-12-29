import json
import os
import csv
import torch
from datetime import datetime


def init_logs_folder(savedir_base):
    exp_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    savedir = os.path.join(savedir_base, exp_date)

    os.makedirs(savedir, exist_ok=True)

    return savedir


def init_exp_log_folder(savedir, exp_dict):

    exp_str = ""
    for exp_field in exp_dict.keys():
        if exp_field in ["dataset", "model", "batch_size", "runs"]:
            exp_str += str(exp_dict[exp_field]) + "_"

    for exp_field in exp_dict.keys():
        if "opt" in exp_field:
            for exp_field_opt in exp_dict['opt'].keys():
                exp_str += str(exp_dict['opt'][exp_field_opt]) + "_"

    exp_str = exp_str[:-1]
    
    expdir = os.path.join(savedir, exp_str)
    os.makedirs(expdir, exist_ok=True)

    return expdir


def init_csv(savedir, csv_name, col_names):
    csv_path = os.path.join(savedir, csv_name)

    with open(csv_path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)

        writer.writerow(col_names)


def append_row_csv(savedir, csv_name, row):
    csv_path = os.path.join(savedir, csv_name)

    with open(csv_path, 'a', newline='') as csv_file:
        writer = csv.writer(csv_file)

        writer.writerow(row)


def append_rows_csv(savedir, csv_name, rows):
    csv_path = os.path.join(savedir, csv_name)

    with open(csv_path, 'a', newline='') as csv_file:
        writer = csv.writer(csv_file)

        writer.writerows(rows)


def save_json(fname, data, makedirs=True):
    fname = str(fname)
    dirname = os.path.dirname(fname)
    if makedirs and dirname != "":
        os.makedirs(dirname, exist_ok=True)
    with open(fname, "w") as json_file:
        json.dump(data, json_file, indent=4, sort_keys=True)


def save_checkpoint(expdir, epoch, iterations, full_time, model, opt):

    checkpoint = {
        "epoch": epoch,
        "full_time": full_time,
        "iterations": iterations,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
    }

    torch.save(checkpoint, os.path.join(expdir, "checkpoint.pth"))


def load_checkpoint(expdir, model, opt):

    checkpoint = torch.load(os.path.join(expdir, "checkpoint.pth"))

    model.load_state_dict(checkpoint["model_state_dict"])
    opt.load_state_dict(checkpoint["optimizer_state_dict"])
    
    return checkpoint["epoch"], checkpoint["iterations"], checkpoint["full_time"]
