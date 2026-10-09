import os
import torch
import numpy as np
from typing import Any, Dict, Union


class BookKeeping(object):
    """
    A utility class for book-keeping tensors and metadata during training, testing, and evaluation.
    TODO: Implement aggregating a distributed variable in MASTER_PROC and scattering it across all 
    processes.
    Attributes:
        data (Dict[str, Any]): Dictionary to store tensors and metadata.
    """

    def __init__(self):
        """
        Initializes an empty BookKeeping object.
        """
        self._data = {}

    def addEntry(self, key: str, value: Any):
        """
        Adds a key-value pair to the book-keeping data.
        
        Args:
            key (str): Key under which the value will be stored.
            value (Any): Value to be stored. Can be a tensor, list, or any serializable object.
        """
        if isinstance(value, torch.Tensor):
            value = value.cpu()
        self._data[key] = value

    def __len__(self):
        return len(self._data)
    
    def getEntry(self, key: str) -> Any:
        """
        Retrieves a value associated with a given key.
        
        Args:
            key (str): Key of the value to retrieve.
        
        Returns:
            Any: Value associated with the key.
        """
        return self._data.get(key, None)

    def exists(self, key):
        """
        Retrieves a value associated with a given key.
        
        Args:
            key (str): Key of the value to check against.
        
        Returns:
            bool: True, if the value with key exits.
        """
        if key in self._data.keys():
            return True
        else:
            return False

    def addRunningEntry(
        self, 
        name: str, 
        entry: Union[np.array, np.ndarray, torch.Tensor], 
        concatDim=0
    ):
        if self.exists(name):
            oldEntry = self.getEntry(name)
            if isinstance(entry, torch.Tensor):
                entryBK = torch.concatenate(
                    [oldEntry, entry.to('cpu').unsqueeze(concatDim)], 
                    dim=concatDim
                )
            else:
                entryBK = np.concatenate(
                    [oldEntry, np.expand_dims(entry, concatDim)], 
                    axis=concatDim
                )
        else:
            if isinstance(entry, torch.Tensor):
                entryBK = entry.to('cpu').unsqueeze(concatDim)
            else:
                entryBK = np.expand_dims(entry, concatDim)
        
        self.addEntry(name, entryBK)

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()
    
    def save(self, filePath: str):
        """
        Saves the book-keeping data to a file.
        
        Args:
            filePath (str): Path to the file where data will be saved.
        """
        if os.path.exists(filePath):
            os.remove(filePath)
        torch.save(self._data, filePath)

    def load(self, filePath: str):
        """
        Loads book-keeping data from a file.
        
        Args:
            filePath (str): Path to the file to load data from.
        """
        self._data = torch.load(filePath, weights_only=False)

    def reset(self):
        """
        Clears all stored data.
        """
        self._data.clear()

    def summarize(self) -> Dict[str, Any]:
        """
        Provides a summary of the stored data.
        
        Returns:
            Dict[str, Any]: A dictionary with keys and summary statistics of the data.
        """
        summary = {}
        for key, value in self._data.items():
            if isinstance(value, torch.Tensor) or isinstance(value, np.ndarray):
                summary[key] = {
                    "shape": value.shape,
                    "dtype": value.dtype
                }
            else:
                summary[key] = {"type": type(value)}
        return summary
