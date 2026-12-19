#This is in it's own file to faciliate easier pickling for multiprocessing.
from scib.metrics import pc_regression 
import warnings

def r2_score(dim, batch_labels, **kwargs):  
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        return pc_regression(dim, batch_labels, **kwargs)

