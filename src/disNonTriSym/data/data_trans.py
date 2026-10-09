from typing import List, Callable, Any, Union
import numpy as np
import torch

class ToTensor(object):
    """
    Converts the input data to a PyTorch tensor.
    """

    def __call__(self, sample: Any):
        """
        Converts the sample to a torch.Tensor.

        Args:
            sample (numpy.ndarray or similar): Input data to convert.

        Returns:
            torch.Tensor: Converted tensor.
        """
        return torch.tensor(sample)


class Normalize(object):
    """
    Normalizes the input data to have zero mean and unit variance.

    Attributes:
        _mean (float): Mean value for normalization.
        _std (float): Standard deviation for normalization.
    """

    def __init__(
        self, 
        mean: Union[float, np.ndarray, torch.Tensor], 
        std: Union[float, np.ndarray, torch.Tensor], 
        coords: List[int]=None
    ):
        """
        Initializes the Normalize transformation.

        Args:
            mean (Union[float, np.ndarray, torch.Tensor]): Mean value for normalization.
            std (Union[float, np.ndarray, torch.Tensor]): Standard deviation for normalization.
        """
        self._mean = torch.tensor(mean)
        self._std  = torch.tensor(std)
        if coords:
            # Mean setting
            tempMean           = self._mean
            self._mean         = torch.zeros_like(self._mean)
            self._mean[coords] = tempMean[coords]
            # Std setting
            tempStd           = self._std
            self._std         = torch.ones_like(self._std)
            self._std[coords] = tempStd[coords]

    def __call__(self, sample: torch.Tensor):
        """
        Applies normalization to the sample.

        Args:
            sample (torch.Tensor): Input data to normalize.

        Returns:
            torch.Tensor: Normalized data.
        """
        self._mean = self._mean.to(sample.device)
        self._std  = self._std.to(sample.device)
        if len(sample.size()) == 1:
            return (sample - self._mean) / self._std
        else:
            return (sample - self._mean.unsqueeze(0)) / self._std.unsqueeze(0)
    @property
    def mean(self):
        return self._mean
    @mean.setter
    def mean(self, mean):
        self._mean = mean
        
    @property
    def std(self):
        return self._std
    @std.setter
    def std(self, std):
        self._std = std


class TransformChain(object):
    """
    A chain of data transformations.

    Attributes:
        _transforms (List[Callable]): List of transformations to apply.
    """

    def __init__(self, transforms: List[Callable]):
        """
        Initializes the transformation chain.

        Args:
            transforms (List[Callable]): A list of transformations to chain.
        """
        self._transforms = transforms

    def append(self, transform: Callable):
        if transform is not None:
            self._transforms.append(transform)

    def prepend(self, transform: Callable):
        if transform is not None:
            self._transforms.insert(0, transform)
    
    def __call__(self, sample: Any):
        """
        Applies the sequence of transformations to the input sample.

        Args:
            sample (Any): Input data to transform.

        Returns:
            Any: Transformed data.
        """
        for transform in self._transforms:
            sample = transform(sample)
        return sample
    