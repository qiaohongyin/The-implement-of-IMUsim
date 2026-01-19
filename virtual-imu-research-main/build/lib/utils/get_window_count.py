from dataclasses import dataclass


@dataclass
class WindowIndex:
    key: str
    start: int
    end: int
    
    
def get_window_count(length: int, window_size: int, stride: int) -> int:
    """ Get the number of windows that can be extracted from a sequence of a given length with a given window size and stride.

    Args:
        length (int): The length of the sequence.
        window_size (int): The size of the window.
        stride (int): The stride of the window.

    Returns:
        int: The number of windows that can be extracted from the sequence.
    """

    return (length - window_size) // stride + 1