import torchvision

from Datasets.base_datasets.base_dataset import BaseDataset


class MNIST(BaseDataset):
    
    def __init__(self, datadir, train_flag):
        self.dataset = torchvision.datasets.MNIST(
            datadir, train=train_flag,
            download=True,
            transform=torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.5,), (0.5,))
        ]))

        self.output_size = 10