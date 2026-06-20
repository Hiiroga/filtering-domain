import numpy as np


# Transcribed from "CLO 2-CB-exercise spatial filter.pdf".
DEFAULT_IMAGE = np.array(
    [
        [0, 10, 1, 8, 1, 8, 8, 1],
        [8, 0, 8, 1, 28, 0, 10, 1],
        [29, 10, 29, 28, 28, 29, 28, 1],
        [3, 10, 3, 1, 5, 0, 3, 6],
        [28, 0, 28, 29, 1, 1, 10, 15],
        [28, 1, 29, 10, 10, 1, 10, 1],
        [29, 28, 28, 0, 12, 29, 3, 21],
        [29, 30, 3, 1, 5, 0, 1, 6],
    ],
    dtype=float,
)
