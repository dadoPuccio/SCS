import torch


class BaseDataset(torch.utils.data.Dataset):
    
    def __init__(self):
        self.dataset = None
        self.output_size = None

    def __getitem__(self, index):
        data, target = self.dataset.__getitem__(index)
        return data, target, index

    def __len__(self):
        return len(self.dataset)