import torchvision

from Datasets.base_datasets.base_dataset import BaseDataset


class CIFAR10(BaseDataset):
    
    def __init__(self, datadir, train_flag, augment):

        if train_flag and augment:
            transform_function = torchvision.transforms.Compose([
                torchvision.transforms.RandomAffine(0.0, translate=(0.1, 0.1), shear=0, fill=0), 
                torchvision.transforms.RandomCrop(32, padding=4), 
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

        self.dataset = torchvision.datasets.CIFAR10(
            root=datadir,
            train=train_flag,
            download=True,
            transform=transform_function
        )

        self.output_size = 10
        

class CIFAR100(BaseDataset):
    
    def __init__(self, datadir, train_flag, augment):

        if train_flag and augment:
            transform_function = torchvision.transforms.Compose([
                torchvision.transforms.RandomAffine(0.0, translate=(0.1, 0.1), shear=0, fill=0), 
                torchvision.transforms.RandomCrop(32, padding=4), 
                torchvision.transforms.RandomHorizontalFlip(), 
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                 (0.2023, 0.1994, 0.2010)),
            ])
        else:
            transform_function = torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                 (0.2023, 0.1994, 0.2010)),
            ])

        self.dataset = torchvision.datasets.CIFAR100(
            root=datadir,
            train=train_flag,
            download=True,
            transform=transform_function
        )

        self.output_size = 100
