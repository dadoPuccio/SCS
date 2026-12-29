import torchvision
import torch

from Datasets.base_datasets.base_dataset import BaseDataset


class EuroSAT(BaseDataset):
    
    def __init__(self, datadir, train_flag, augment):

        if train_flag and augment:
            transform_function = torchvision.transforms.Compose([
                torchvision.transforms.RandomAffine(0.0, translate=(0.1, 0.1), shear=0, fill=0), 
                torchvision.transforms.RandomCrop(64, padding=4), 
                torchvision.transforms.RandomHorizontalFlip(), 
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                 (0.2023, 0.1994, 0.2010)),
            ])
            transform_function.transforms.insert(0, torchvision.transforms.RandAugment(1,1))
        else:
            transform_function = torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                 (0.2023, 0.1994, 0.2010)),
            ])

        dataset = torchvision.datasets.EuroSAT(
            root=datadir,
            download=True,
            transform=transform_function
        )

        generator = torch.Generator().manual_seed(42)
        
        train_dataset, val_dataset = torch.utils.data.random_split(dataset,
                                                                   [21600, 5400],
                                                                   generator=generator)
        
        if train_flag:
            self.dataset = train_dataset
        else:
            self.dataset = val_dataset

        self.output_size = 10