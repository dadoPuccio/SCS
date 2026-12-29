# Safely Exploring Large Momentum Steps with Stochastic Curve Searches
Implementation of SCS proposed in

[Pucci D., Donnini F., Mansueto P. and Lapucci M. - Safely Exploring Large Momentum Steps with Stochastic Curve Searches - Transactions on Machine Learning Research (TMLR) (2026)](https://openreview.net/forum?id=Uk4Y5Ng0vb)

## Installation

In order to execute the code, you will need a working [Anaconda](https://www.anaconda.com/) installation. We recommend creating a new conda environment using the following commands:
```
conda env create -f conda_env.yml
conda activate scs_env
pip install -r pip_req.txt
```

## Usage
In order to run the experiments, execute the following:
```
python main.py [options]
```
The following required arguments shall be specified:

<div align='center'>
  
| Argument           | Type    | Description                                          |
|-----------------------|---------|------------------------------------------------------|
| `--exp_groups`    | `str`   | List of experiment groups to run                   |
| `--dataset_dir`           | `str`   | Directory where to save the datasets (downloaded automatically) |
| `--output_dir`      | `str`   | Directory where to save the experiment outputs                         |

</div>

The file ```exp_configs.py``` specifies the experiments available and their configurations.

An example usage is:
```
python main.py --exp_groups mnist_mlp_time --dataset_dir Datasets --output_dir Results
```

## Acknowledgements
Our experimental framework is composed of code from [SLS](https://github.com/IssamLaradji/sls), [PoNoS](https://github.com/leonardogalli91/PoNoS), [MoMo](https://github.com/fabian-sp/MoMo) and [Haven](https://github.com/haven-ai/haven-ai).

## Contact

If you have any question, feel free to contact us:

[Davide Pucci](https://webgol.dinfo.unifi.it/pages/davide_pucci/), [Pierluigi Mansueto](https://webgol.dinfo.unifi.it/pages/pierluigi_mansueto/)<br>
Global Optimization Laboratory ([GOL](https://webgol.dinfo.unifi.it/))<br>
University of Florence<br>
Email: davide dot pucci at unifi dot it, pierluigi dot mansueto at unifi dot it

