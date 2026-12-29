import os
import torch
import time
import numpy as np

from Datasets.dataset_factory import DatasetFactory
from Models.model_factory import ModelFactory
from Metrics.metrics_wrapper import MetricsWrapper
from Optimizers.optimizer_factory import OptimizerFactory
from Utils.logs_utils import init_exp_log_folder, save_json, init_csv, append_row_csv, append_rows_csv, save_checkpoint
from exp_configs import NUM_WORKERS


def train_process(exp_dict, output_dir, dataset_dir):

    expdir = init_exp_log_folder(output_dir, exp_dict)
    save_json(os.path.join(expdir, 'params.json'), exp_dict)
    
    print()
    print('Experiment saved in %s' % expdir)

    seed = 42 + exp_dict['runs']
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_set = DatasetFactory.get_dataset(dataset_name=exp_dict["dataset"],
                                           dataset_dir=dataset_dir,
                                           train_flag=True)

    val_set_eval = DatasetFactory.get_dataset(dataset_name=exp_dict["dataset"],
                                              dataset_dir=dataset_dir,
                                              train_flag=False)
    
    train_set_eval = DatasetFactory.get_dataset(dataset_name=exp_dict["dataset"],
                                                dataset_dir=dataset_dir,
                                                train_flag=True,
                                                augment=False) 
    
    print("Number of training samples:", len(train_set))
    print("Number of validation samples:", len(val_set_eval))

    model = ModelFactory.get_model(exp_dict["model"], input_shape=train_set[0][0].shape, output_size=train_set.output_size)
    model = model.to(device)

    loss_function = MetricsWrapper.get_metric_function(exp_dict["loss_func"])

    opt = OptimizerFactory.get_optimizer(opt_dict=exp_dict["opt"],
                                         params=model.parameters())
    
    # Train Loader
    train_loader = torch.utils.data.DataLoader(train_set,
                                               drop_last=False,
                                               shuffle=True,
                                               batch_size=exp_dict["batch_size"],
                                               num_workers=NUM_WORKERS, 
                                               pin_memory=True)
    
    # Eval loaders 
    val_loader_eval = torch.utils.data.DataLoader(val_set_eval,
                                                  drop_last=False,
                                                  shuffle=False,
                                                  batch_size=1024,
                                                  num_workers=NUM_WORKERS, 
                                                  pin_memory=True)
    
    train_loader_eval = torch.utils.data.DataLoader(train_set_eval,
                                                    drop_last=False,
                                                    shuffle=False,
                                                    batch_size=1024,
                                                    num_workers=NUM_WORKERS, 
                                                    pin_memory=True)
    
    iterations = 0
    full_time = 0 

    epoch = 0

    while epoch < exp_dict['max_epoch']:

        epoch_stats = {}

        epoch_stats['epoch'] = epoch

        if exp_dict["opt"]["name"] not in ['sgd', 'adam']:
            opt.new_epoch()

        # Compute metrics on whole Training dataset and the Validation dataset
        all_dataset_metrics_train = MetricsWrapper.compute_metric_on_dataset(model, 
                                                                             train_loader_eval, 
                                                                             metric_names=[exp_dict["loss_func"], exp_dict["acc_func"]], 
                                                                             device=device)
        
        if np.isnan(all_dataset_metrics_train[exp_dict["loss_func"]]):
            print("The loss is NAN!")
            break

        for metric_name in all_dataset_metrics_train.keys():
            epoch_stats["train_" + metric_name.split("_")[1]] = all_dataset_metrics_train[metric_name]

        all_dataset_metrics_val = MetricsWrapper.compute_metric_on_dataset(model, 
                                                                           val_loader_eval, 
                                                                           metric_names=[exp_dict["loss_func"], exp_dict["acc_func"]], 
                                                                           device=device)

        for metric_name in all_dataset_metrics_val.keys():
            epoch_stats["val_" + metric_name.split("_")[1]] = all_dataset_metrics_val[metric_name]

        model.train()

        s_time = time.time()
        mini_batch_stats = train_loop(train_loader, opt, loss_function, model, iterations, device, exp_dict['opt']['name'])
        e_time = time.time() 

        iterations = mini_batch_stats['iter'][-1]

        epoch_stats["train_epoch_time"] = e_time - s_time
        full_time += (e_time - s_time)
        epoch_stats["time"] = full_time

        # Record metrics
        if exp_dict["opt"]["name"] not in ['sgd', 'adam']: 

            for stat in opt.state.keys():

                if "all_" in stat:
                    
                    mini_batch_stats[stat] = opt.state[stat]
                    avg_stat_name = 'avg_' + stat.split("all_")[1]
                    epoch_stats[avg_stat_name] = sum(opt.state[stat]) / max(len(opt.state[stat]), 1)

                else:
                    epoch_stats[stat] = opt.state[stat]

        if epoch == 0:
            log_string = ""
            for stat in epoch_stats.keys():
                log_string += stat + " " * max(20 - len(stat), 0) 

            print()
            print(log_string)

            init_csv(expdir, "epoch_stats.csv", [stat for stat in epoch_stats.keys()])
            init_csv(expdir, "minibatch_stats.csv", [stat for stat in mini_batch_stats.keys()])

        log_string = ""
        for stat in epoch_stats.keys():
            val = epoch_stats[stat]
            if type(val) == int:
                val = "{:6d}".format(val)
            else:
                val = "{:12.5f}".format(val)
            
            log_string += val + " " * max(20 - len(val), 0) 

        print(log_string)

        append_row_csv(expdir, "epoch_stats.csv", [val for val in epoch_stats.values()])
        append_rows_csv(expdir, "minibatch_stats.csv", list(zip(*[val for val in mini_batch_stats.values()])))

        if full_time > exp_dict['max_time']:
            print()
            print('Max Time Reached')
            break

        epoch += 1

    save_checkpoint(expdir, epoch, iterations, full_time, model, opt)
    
    if full_time <= exp_dict['max_time']:
        print()

    print('Experiment completed')


def train_loop(train_loader, opt, loss_function, model, iterations, device, opt_name):
    
    mini_batch_stats = {}
    mini_batch_stats['iter'] = []

    if opt_name in ['sgd', 'adam']:
        mini_batch_stats['all_loss'] = []
    
    for images, labels, _ in train_loader:
        images, labels = images.to(device), labels.to(device)

        opt.zero_grad()

        if opt_name not in ['sgd', 'adam']:
            closure = lambda: loss_function(model, images, labels)
            opt.step(closure)
        else:
            loss = loss_function(model, images, labels)
            loss.backward()
            opt.step()

            mini_batch_stats["all_loss"].append(loss.item())

        iterations += 1
        mini_batch_stats['iter'].append(iterations)

    return mini_batch_stats