
import torch
import torchvision
from torchvision import transforms
from torchvision import datasets
import os
import torch.utils.data
import random
from torch.utils.data import random_split

ROOT = "./data"
shapes_dict = {'cifar10': [3, 32, 32], "cifar100": [3, 32, 32], "tiny-imagenet": [3, 64, 64]}
datasets_dict = {'cifar10': datasets.CIFAR10, "cifar100": datasets.CIFAR100, "imagenet": datasets.ImageFolder}
dir_dict = {'cifar10': "CIFAR10", 'cifar100': "CIFAR100", "imagenet": "imagenet"}
cls_dict = {'cifar10': 10, 'cifar100': 100, "imagenet": 200}

class IndexDataset(torch.utils.data.Dataset):

    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, idx):
        return self.dataset[idx] + (idx,)

    def __len__(self):
        return len(self.dataset)


def load_data(dataset, batch_size, num_workers, data_dir=ROOT, test_batch_size=None, download=False):
    if dataset not in ('cifar10', 'cifar100'):
        raise ValueError("dataset must be either 'cifar10' or 'cifar100'")

    dir_ = os.path.join(data_dir, dir_dict[dataset])
    train_transform = transforms.Compose([transforms.Pad(padding=4), transforms.ToTensor()])
    test_transform = transforms.ToTensor()
    dataset_f = datasets_dict[dataset]

    train_data = dataset_f(dir_, train=True, transform=train_transform, download=download)

    train_data = IndexDataset(train_data)

    test_data = dataset_f(dir_, train=False, transform=test_transform, download=download)

    if test_batch_size is None:
        test_batch_size = batch_size

    train_loader = torch.utils.data.DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=num_workers)
    test_loader = torch.utils.data.DataLoader(dataset=test_data, batch_size=test_batch_size, shuffle=False, pin_memory=True, num_workers=num_workers)

    return train_loader, test_loader, len(train_data)


def load_data_imagenet_val(dataset, batch_size, num_workers, data_dir=ROOT):
    assert dataset == 'imagenet'
    test_transform = transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor()])

    dir_ = os.path.join(data_dir, dir_dict[dataset])
    dataset_f = datasets_dict[dataset]

    test_data = dataset_f(os.path.join(dir_, "val"), transform=test_transform)

    test_loader = torch.utils.data.DataLoader(dataset=test_data, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=num_workers)

    return test_loader


def load_data_tiny_imagenet(batch_size, num_workers, data_dir=None):
    dir_ = data_dir or os.path.join(ROOT, 'tiny-imagenet-200')
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_data = datasets.ImageFolder(os.path.join(dir_, 'train'), transform=transform)
    train_data = IndexDataset(train_data)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, pin_memory=True,num_workers=num_workers)

    test_set = datasets.ImageFolder(os.path.join(dir_, 'test'), transform=transform)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False, pin_memory=True,num_workers=num_workers)

    return train_loader, test_loader, len(train_data)



