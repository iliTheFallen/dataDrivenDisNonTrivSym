import os
import numpy as np
import torch
from torch.utils.data import (
    Dataset, 
    DataLoader, 
    DistributedSampler
)

from disNonTriSym.data.data_trans import ToTensor, TransformChain

class BaseDataset(Dataset):
    """
    A base dataset class for PyTorch that supports distributed sampling,
    padding for distributed data loaders, and custom data transforms.

    Attributes:
        _inputData (torch.Tensor or np.ndarray): The input dataset.
        _origDataSize (int): Original number of samples in the dataset.
        _padForDistSmplr (bool): Whether padding is applied for distributed sampling.
        _transforms (TransformChain): The transformations applied to dataset samples.
    """

    @staticmethod
    def createDataLoader(
        dataset, 
        batchSize, 
        shuffle=True, 
        numWorkers=0, 
        rank=-1, 
        worldSize=1, 
        sampler=None, 
        dropLast=False
    ):
        """
        Creates a DataLoader for the given dataset.

        Args:
            dataset (Dataset): The dataset to load.
            batchSize (int): Batch size for data loading.
            shuffle (bool): Whether to shuffle the data (default: True).
            numWorkers (int): Number of worker threads for loading data (default: 0).
            rank (int): Rank of the current process (default: -1).
            worldSize (int): Total number of processes in distributed training (default: 1).
            sampler (Sampler, optional): Custom sampler for distributed training.
            dropLast (bool): Whether to drop the last incomplete batch.

        Returns:
            tuple: The sampler and the DataLoader.
        """
        if worldSize > 1 and sampler is None:
            sampler = DistributedSampler(
                dataset, 
                num_replicas=worldSize, 
                rank=rank, 
                shuffle=shuffle, 
                drop_last=dropLast
            )
        dataLoader = DataLoader(
            dataset,
            batch_size=batchSize,
            shuffle=shuffle if worldSize < 2 else False,
            num_workers=numWorkers,
            sampler=sampler,
            drop_last=dropLast,
            pin_memory=(dataset.datasetDevice.type == "cpu"),
        )
        return sampler, dataLoader

    def __init__(
        self, 
        sampleFolder='', 
        fileName='', 
        inputSrc=None, 
        isPadForDistSmplr=True, 
        padDim=0, 
        worldSize=1, 
        transforms=None, 
        subsetIdx=None
    ):
        """
        Initializes the BaseDataset object.

        Args:
            sampleFolder (str): Path to the folder containing sample files.
            fileName (str): Name of the sample file.
            inputSrc (torch.Tensor, optional): Directly provided input data.
            isPadForDistSmplr (bool): Whether to pad data for distributed sampling.
            padDim (int): Dimension along which padding is applied.
            worldSize (int): Total number of processes in distributed training.
            transforms (TransformChain, optional): Transformations to apply to each sample.
            subsetIdx (list or None): Indices for selecting a subset of samples.
        """
        super().__init__()

        isFromFile = bool(sampleFolder and fileName)
        assert isFromFile or inputSrc is not None, (
            "One of 'fileName/sampleFolder' or 'inputSrc' must be non-empty."
        )
        assert not (isPadForDistSmplr and worldSize <= 1), (
            "Padding for distributed sampling requires worldSize > 1."
        )
        assert inputSrc is None or isinstance(inputSrc, torch.Tensor), (
            f"inputSrc must be a torch.Tensor; received {type(inputSrc)}."
        )

        self._isPadForDistSmplr = isPadForDistSmplr

        if transforms is None:
            self._transforms = TransformChain([ToTensor()])
        else:
            transforms.prepend(ToTensor())
            self._transforms = transforms

        if isFromFile:
            self._inputData = self._loadDataFromFile(sampleFolder, fileName)
        elif inputSrc is not None:
            self._inputData = inputSrc
        else:
            raise ValueError("Either 'fileName' or 'inputSrc' must be provided.")

        if subsetIdx is not None:
            self._inputData = self._inputData[subsetIdx, ...]

        self._origDataSize = self._inputData.shape[0]

        if self._isPadForDistSmplr:
            self._inputData = self.padForDistSmplr(
                self._inputData, 
                worldSize, 
                padDim
            )

    @property
    def std(self):
        return self._inputData.std(axis=0)

    @property
    def mean(self):
        return self._inputData.mean(axis=0)

    @property
    def min(self):
        return np.min(self._inputData, axis=0)

    @property
    def max(self):
        return np.max(self._inputData, axis=0)

    @property
    def dims(self):
        return self._inputData.shape

    @staticmethod
    def _loadDataFromFile(folder, fileName):
        """
        Loads dataset from a file.

        Args:
            folder (str): Folder path.
            fileName (str): File name.

        Returns:
            np.ndarray: Loaded data.
        """
        filePath = os.path.join(folder, fileName)
        with open(filePath, 'rb') as f:
            return np.load(f)

    @staticmethod
    def padForDistSmplr(inputData, worldSize, padDim):
        """
        Pads the input data for distributed sampling.

        Args:
            inputData (torch.Tensor or np.ndarray): The input data.
            worldSize (int): Total number of processes in distributed training.
            padDim (int): Dimension to apply padding.

        Returns:
            torch.Tensor or np.ndarray: Padded input data.
        """
        N = inputData.shape[padDim]
        leftovers = N % worldSize
        if leftovers > 0:
            paddingShape = list(inputData.shape)
            paddingShape[padDim] = worldSize - leftovers
            padding = (
                torch.full(paddingShape, float('nan')) 
                if isinstance(inputData, torch.Tensor)
                else np.full(paddingShape, np.nan)
            )
            return (
                torch.cat([inputData, padding], dim=padDim) 
                if isinstance(inputData, torch.Tensor)
                else np.concatenate([inputData, padding], axis=padDim)
            )
        return inputData

    def __len__(self):
        return self._inputData.shape[0]

    def __getitem__(self, idx):
        item = self._inputData[idx, ...]
        if len(item.shape) == 1:
            idx  = torch.tensor(item[0]).unsqueeze(-1)
            item = self._transforms(item[1:])
        else: # Necessary if a slice-typed idx is specified
            idx  = torch.tensor(item[:, 0]).unsqueeze(-1)
            item = self._transforms(item[:, 1:])
        item = torch.concatenate([idx, item], dim=-1)
        return item

    def __getitems__(self, indices : list):
        items = self._inputData[indices, ...]
        idx   = torch.tensor(items[:, 0]).unsqueeze(-1) # (B, 1)
        items = self._transforms(items[:, 1:])
        items = torch.concatenate([idx, items], dim=-1)
        items = torch.split(items, 1, dim=0)
        return [i.squeeze(0) for i in items]

    @property
    def origDataSize(self):
        """Returns the original size of the dataset."""
        return self._origDataSize

    @property
    def isPadForDistSmplr(self):
        """Returns whether padding for distributed sampling is enabled."""
        return self._isPadForDistSmplr

    @property
    def datasetDevice(self):
        """Returns the device of the dataset (CPU or GPU)."""
        return (
            torch.device("cpu") 
            if isinstance(self._inputData, np.ndarray) 
            else self._inputData.device
        )

    @property
    def transforms(self):
        return self._transforms

