import torchvision

from Datasets.base_datasets.base_dataset import BaseDataset


class FashionMNIST(BaseDataset):
    def __init__(self, datadir, train_flag):
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.5), (0.5))
        ])

        self.dataset = torchvision.datasets.FashionMNIST(datadir, download=True, train=train_flag, transform=transform)

        self.output_size = 10