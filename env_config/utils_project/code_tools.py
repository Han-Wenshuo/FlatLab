import os
import math


def get_unique_filename(base_filename, extension=".png"):
    counter = 0
    filename = f"{base_filename}_{counter}{extension}"
    while os.path.exists(filename):
        counter += 1
        filename = f"{base_filename}_{counter}{extension}"

    return filename


def float_truncate(num):
    """
    Keep four decimal places.
    """
    result = math.trunc(num * 1e4) / 1e4

    return result
