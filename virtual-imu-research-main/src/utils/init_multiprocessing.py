import multiprocessing
from logging import StreamHandler, Formatter


def init_logger():
    logger = multiprocessing.get_logger()
    logger.setLevel("INFO")
    handler = StreamHandler()
    handler.setFormatter(Formatter("[%(asctime)s][%(name)s][pid:%(process)d][%(levelname)s] - %(message)s"))
    logger.addHandler(handler)
    
    return logger


def get_multiprocessing_logger():
    return multiprocessing.get_logger()