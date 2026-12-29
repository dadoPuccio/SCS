import torch

from Models.base_networks.res_net.no_batch_norm.res_net_nbn_utils import signal_propagation_metrics, xavier_normal_residual_conv
from Models.base_networks.res_net.no_batch_norm.basic_block_nbn import BasicBlockNBN


class ResNetNBN(torch.nn.Module):
    def __init__(self, num_blocks, num_classes=10, conf_params={"c": 2.0, "init": [0, 1, 2, 3]}, fan="fan_out"):
        super(ResNetNBN, self).__init__()
        self.in_planes = 64

        self.conf_params = conf_params

        self.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=0, bias=False)
        self.layer1 = self._make_layer(BasicBlockNBN, 64, num_blocks[0], stride=1, conf_params=conf_params, fan=fan)
        self.layer2 = self._make_layer(BasicBlockNBN, 128, num_blocks[1], stride=2, conf_params=conf_params, fan=fan)
        self.layer3 = self._make_layer(BasicBlockNBN, 256, num_blocks[2], stride=2, conf_params=conf_params, fan=fan)
        self.layer4 = self._make_layer(BasicBlockNBN, 512, num_blocks[3], stride=2, conf_params=conf_params, fan=fan)
        self.classifier = torch.nn.Linear(512 * BasicBlockNBN.expansion, num_classes, bias=True)
        self.pad = torch.nn.ReplicationPad2d(padding=1)

        self.forward_hooks = []
        self.backward_hooks = []

        # initialization
        xavier_normal_residual_conv(self.conv1.weight, mode=fan, dim=conf_params["init"], fan_expansion=1.0)
        torch.nn.init.xavier_normal_(self.classifier.weight)
        torch.nn.init.zeros_(self.classifier.bias)

    def _make_layer(self, block, planes, num_blocks, stride, conf_params, fan):
        strides = [stride] + [1] * (num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride=stride, conf_params=conf_params, fan=fan))
            self.in_planes = planes * block.expansion
        return torch.nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(self.pad(x))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = torch.nn.functional.relu(self.layer4(out))
        out = torch.nn.functional.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out
