import torch

from Models.base_networks.res_net.no_batch_norm.res_net_nbn_utils import signal_propagation_metrics, xavier_normal_residual_conv, kaiming_normal_residual_conv


class BasicBlockNBN(torch.nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, conf_params={"c": 2.0, "init": [0, 1, 2, 3]}, fan="fan_out"):
        super(BasicBlockNBN, self).__init__()

        self.conf_params = conf_params

        self.bn1 = torch.nn.Identity()
        self.conv1 = torch.nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=0, bias=False)
        self.bn2 = torch.nn.Identity()
        self.conv2 = torch.nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=0, bias=False)

        self.dummy = torch.nn.Identity()

        self.pad = torch.nn.ReplicationPad2d(padding=1)

        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = torch.nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False)
        else:
            self.shortcut = torch.nn.Identity()

        self.forward_hooks = []
        self.backward_hooks = []

        # initialization
        kaiming_normal_residual_conv(self.conv1.weight, mode=fan, coeff=self.conf_params['c'], dim=self.conf_params["init"], fan_expansion=1.0)
        kaiming_normal_residual_conv(self.conv2.weight, mode=fan, coeff=self.conf_params['c'], dim=self.conf_params["init"], fan_expansion=1.0)
        if isinstance(self.shortcut, torch.nn.Conv2d):
            xavier_normal_residual_conv(self.shortcut.weight, mode=fan, dim=self.conf_params["init"], fan_expansion=1.0)

    def forward(self, x):
        shortcut = self.shortcut(x)
        out = torch.nn.functional.relu(self.bn1(x))
        out = self.conv1(self.pad(out))
        out = torch.nn.functional.relu(self.bn2(out))
        out = self.conv2(self.pad(out))
        activation = self.dummy(out + shortcut)
        return activation
