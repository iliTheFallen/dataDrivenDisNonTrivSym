from functools import wraps
import traceback

INDENT = 4*' '

def funcCallStackTrace(func):
    """
    Stolen from 'https://stackoverflow.com/a/48653175/687483'
    """
    @wraps(func)
    def wrapped(*args, **kwds):
        # Get all but last line returned by traceback.format_stack()
        # which is the line below.
        callstack = '\n'.join([INDENT+line.strip() for line in traceback.format_stack()][:-1])
        print('{}() called:'.format(func.__name__))
        print(callstack)
        return func(*args, **kwds)
    return wrapped
    
