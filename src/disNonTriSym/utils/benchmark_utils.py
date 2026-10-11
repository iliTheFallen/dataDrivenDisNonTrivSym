import time
from datetime import timedelta
import torch

def formatTime(seconds):
    """
    Format time as HH:MM:SS,mmm 
    """
    delta         = timedelta(seconds=seconds)
    formattedTime = str(delta)[:-3]  # Removes microseconds and keeps milliseconds
    return formattedTime

def simpleFuncBenchmark(fn, *args, **kwargs):
    """
    Measure execution time of a function.
    """
    torch.cuda.synchronize()  # Ensure all ops finish before timing (for GPU)
    start  = time.perf_counter()
    result = fn(*args, **kwargs)  # Call the function
    torch.cuda.synchronize()  # Ensure completion before stopping timer
    end = time.perf_counter()
    return result, end - start # In seconds
