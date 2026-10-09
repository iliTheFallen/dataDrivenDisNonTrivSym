from typing import List
import enum
import torch
from torch.func import debug_unwrap

from disNonTriSym.data.book_keeping import BookKeeping


class LoggingInfo(enum.Enum):
    REG_SCALE_MAX  = "scale_max"
    REG_SCALE_MEAN = "scale_mean"
    REG_COEF_DIFF  = "coef_diff"
    REG_COEF_L1    = "coef_l1"
    REG_ENTROPY    = "entropy"
    REG_BASE_L1    = "base_l1"
    REG_LOSS       = "reg_loss"


class KANLinearLogger(object):

    def __init__(self, file_path=None):
        self._book_keeping = BookKeeping()
        if not (file_path is None):
            self.load_kan_log(file_path)

    def add_log_entry(
        self, 
        loss: torch.Tensor, 
        last_scale: torch.Tensor, 
        coef_l1: torch.Tensor,
        coef_diff: torch.Tensor, 
        entropy: torch.Tensor, 
        base_l1: torch.Tensor
    ):
        # Total regularizer cost
        self._add_log_entry(LoggingInfo.REG_LOSS, loss)
        # LAST_SCALE
        self._add_log_entry(LoggingInfo.REG_SCALE_MAX, last_scale.max())
        self._add_log_entry(LoggingInfo.REG_SCALE_MEAN, last_scale.mean())
        # COEF_L1
        self._add_log_entry(LoggingInfo.REG_COEF_L1, coef_l1)
        # COEF_DIFF
        self._add_log_entry(LoggingInfo.REG_COEF_DIFF, coef_diff)
        # ENTROPY
        self._add_log_entry(LoggingInfo.REG_ENTROPY, entropy)
        # BASE_L1
        self._add_log_entry(LoggingInfo.REG_BASE_L1, base_l1)

    def _add_log_entry(self, entry_name: LoggingInfo, entry_value: torch.Tensor):
        if entry_value is None:
            return
        entry_value = debug_unwrap(entry_value).squeeze() # Creates an additiona dim.
        self._book_keeping.addRunningEntry(entry_name.value, entry_value)

    def save_kan_log(self, file_path: str):
        
        self._book_keeping.save(file_path)
        print(
            f"Log-data for KAN layer is saved into {file_path}!", 
            flush=True
        )

    def load_kan_log(self, file_path: str):
        
        print(
            f"Loading log-data for KAN layer from {file_path}!", 
            flush=True
        )
        self._book_keeping.load(file_path)
    
    def get_log_entry(self, entry: LoggingInfo):
        return self._book_keeping.getEntry(entry.value)



class KANLogger(object):

    def __init__(
        self, 
        num_layers: int, 
        in_dims: List[int], 
        file_paths: List[str]=None
    ):
        assert num_layers == len(in_dims)
        
        self.num_layers         = num_layers
        self.in_dims            = in_dims
        self._kanLinear_loggers = self._create_linear_loggers(num_layers, file_paths=file_paths)


    def _create_linear_loggers(self, num_layers: int, file_paths: List[str]=None):
        kanLinear_loggers = []
        for i in range(num_layers):
            logger = KANLinearLogger(
                file_path=file_paths[i] if file_paths else None
            )
            kanLinear_loggers.append(logger)
        return kanLinear_loggers

    def _prep_entry(
        self, 
        layer_idx: int, 
        loss: torch.Tensor, 
        last_scale: torch.Tensor, 
        coef_l1: torch.Tensor, 
        coef_diff: torch.Tensor, 
        entropy: torch.Tensor, 
        base_l1: torch.Tensor
    ):
        # Define the idx-range for last_scale tensor
        if layer_idx == 0:
            self._sc_stIdx = 0
        else:
            self._sc_stIdx = self._sc_enIdx
        self._sc_enIdx = self._sc_stIdx + self.in_dims[layer_idx]
        # Extract log information for KANLinear layer with idx=layer_idx
        cur_lo = None if loss is None else loss[layer_idx]
        cur_sc = None if last_scale is None else last_scale[self._sc_stIdx:self._sc_enIdx]
        cur_l1 = None if coef_l1 is None else coef_l1[layer_idx]
        cur_di = None if coef_diff is None else coef_diff[layer_idx]
        cur_en = None if entropy is None else entropy[layer_idx]
        cur_b1 = None if base_l1 is None else base_l1[layer_idx]
        # Reset idx-range for "last_scale" tensor
        if layer_idx == self.num_layers - 1:
            self._sc_stIdx = 0
            self._sc_enIdx = 0
        # Return the processed log information
        return (
            cur_lo, 
            cur_sc, 
            cur_l1, 
            cur_di, 
            cur_en, 
            cur_b1
        )
        
    def add_log_entry(self, *raw_entries):
        for i in range(self.num_layers):
            proc_log_info = self._prep_entry(i, *raw_entries)
            self._kanLinear_loggers[i].add_log_entry(*proc_log_info)

    def save_log(self, file_path: str):
        file_name, ext = file_path.split(".")
        for i, logger in enumerate(self._kanLinear_loggers):
            file_path = f"{file_name}_l#{i+1}.{ext}"
            logger.save_kan_log(file_path)

    def load_log(self, file_path):
        file_name, ext = file_path.split(".")
        for i, logger in enumerate(self._kanLinear_loggers):
            file_path = f"{file_name}_l#{i+1}.{ext}"
            logger.load_kan_log(file_path)
    
    def get_log_entry(self, entry: str):
        entry_vals = []
        for logger in self._kanLinear_loggers:
            entry_vals.append(logger.get_log_entry(entry))
        return entry_vals
