from Datasets.base_datasets.mnist import MNIST
from Datasets.base_datasets.cifar import CIFAR10, CIFAR100
from Datasets.base_datasets.svhn import SVHN
from Datasets.base_datasets.fashion import FashionMNIST
from Datasets.base_datasets.eurosat import EuroSAT


class DatasetFactory:

    @staticmethod
    def get_dataset(dataset_name, dataset_dir, train_flag, augment=True):

        if dataset_name == "mnist":     
            dataset = MNIST(dataset_dir, train_flag)

        elif dataset_name == "fashion":
            dataset = FashionMNIST(dataset_dir, train_flag)

        elif dataset_name == "cifar10":
            dataset = CIFAR10(dataset_dir, train_flag, augment)

        elif dataset_name == "cifar100":
            dataset = CIFAR100(dataset_dir, train_flag, augment)

        elif dataset_name == "svhn":
            dataset = SVHN(dataset_dir, train_flag)

        elif dataset_name == "eurosat":
            dataset = EuroSAT(dataset_dir, train_flag, augment)

        return dataset
