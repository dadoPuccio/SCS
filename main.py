from Utils.parser_utils import get_args
from Utils.logs_utils import init_logs_folder
from Utils.train_utils import train_process

from exp_configs import EXP_GROUPS


args = get_args()

exp_list = []
for exp_group_name in args.exp_groups:
    exp_list += EXP_GROUPS[exp_group_name]

output_dir = init_logs_folder(args.output_dir)

for exp_dict in exp_list:
    train_process(exp_dict=exp_dict,                 # specifies the experiment 
                  output_dir=output_dir,             # specifies the base directory for saving the experiment log
                  dataset_dir=args.dataset_dir)
