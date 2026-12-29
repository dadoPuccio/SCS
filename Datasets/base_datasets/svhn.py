import torchvision

from Datasets.base_datasets.base_dataset import BaseDataset


class SVHN(BaseDataset):
    
    def __init__(self, datadir, train_flag):
        normalize = torchvision.transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))
        transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), normalize,])
        if train_flag:
            split = 'train'
        else:
            split = 'test'
        self.dataset = torchvision.datasets.SVHN(root=datadir, split=split, download=True, transform=transform)

        self.output_size = 10
