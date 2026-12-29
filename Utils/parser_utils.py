import argparse

from exp_configs import EXP_GROUPS


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--exp_groups', help='List of experiment groups to run', nargs='+', required=True, choices=EXP_GROUPS.keys())
    parser.add_argument('--dataset_dir', help='Directory where to save the datasets', required=True)
    parser.add_argument('--output_dir', help='Directory where to save the experiment outputs', required=True)

    return parser.parse_args()