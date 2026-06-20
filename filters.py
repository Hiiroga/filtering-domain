from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


PaddingMode = Literal["constant", "reflect", "edge"]
RoundingMode = Literal["none", "nearest", "floor", "ceil"]


BOX_KERNEL = np.ones((3, 3), dtype=float) / 9.0
WEIGHTED_KERNEL = np.array(
    [[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float
) / 16.0
CONVOLUTION_KERNEL = np.array(
    [[1, 1, 1], [1, 3, 1], [1, 1, 1]], dtype=float
)


@dataclass(frozen=True)
class PixelExplanation:
    neighborhood: np.ndarray
    kernel_used: np.ndarray | None
    products: np.ndarray | None
    raw_result: float
    result: float


def _validate_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=float)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("Citra harus berupa matriks dua dimensi yang tidak kosong.")
    if not np.isfinite(array).all():
        raise ValueError("Semua elemen citra harus berupa angka yang valid.")
    return array


def _validate_kernel(kernel: np.ndarray) -> np.ndarray:
    array = np.asarray(kernel, dtype=float)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("Kernel harus berupa matriks dua dimensi yang tidak kosong.")
    if array.shape[0] % 2 == 0 or array.shape[1] % 2 == 0:
        raise ValueError("Ukuran kernel harus ganjil, misalnya 3 x 3.")
    if not np.isfinite(array).all():
        raise ValueError("Semua elemen kernel harus berupa angka yang valid.")
    return array


def _pad(image: np.ndarray, kernel_shape: tuple[int, int], mode: PaddingMode) -> np.ndarray:
    row_pad = kernel_shape[0] // 2
    col_pad = kernel_shape[1] // 2
    pad_width = ((row_pad, row_pad), (col_pad, col_pad))
    if mode == "constant":
        return np.pad(image, pad_width, mode="constant", constant_values=0)
    if mode in {"reflect", "edge"}:
        return np.pad(image, pad_width, mode=mode)
    raise ValueError(f"Mode padding tidak dikenal: {mode}")


def apply_rounding(values: np.ndarray | float, mode: RoundingMode):
    array = np.asarray(values, dtype=float)
    if mode == "none":
        rounded = array
    elif mode == "nearest":
        rounded = np.sign(array) * np.floor(np.abs(array) + 0.5)
    elif mode == "floor":
        rounded = np.floor(array)
    elif mode == "ceil":
        rounded = np.ceil(array)
    else:
        raise ValueError(f"Mode pembulatan tidak dikenal: {mode}")
    return float(rounded) if rounded.ndim == 0 else rounded


def linear_filter(
    image: np.ndarray,
    kernel: np.ndarray,
    padding: PaddingMode = "constant",
    rounding: RoundingMode = "none",
    convolution: bool = False,
) -> np.ndarray:
    """Apply a same-size linear filter.

    Correlation is used for spatial averaging filters. Set ``convolution=True``
    to rotate the kernel by 180 degrees before multiplication.
    """
    source = _validate_image(image)
    weights = _validate_kernel(kernel)
    effective_kernel = np.flip(weights, axis=(0, 1)) if convolution else weights
    padded = _pad(source, effective_kernel.shape, padding)
    output = np.empty_like(source, dtype=float)

    rows, cols = effective_kernel.shape
    for row in range(source.shape[0]):
        for col in range(source.shape[1]):
            window = padded[row : row + rows, col : col + cols]
            output[row, col] = np.sum(window * effective_kernel)
    return apply_rounding(output, rounding)


def order_filter(
    image: np.ndarray,
    operation: Literal["median", "max", "min"],
    size: int = 3,
    padding: PaddingMode = "constant",
    rounding: RoundingMode = "none",
) -> np.ndarray:
    source = _validate_image(image)
    if size <= 0 or size % 2 == 0:
        raise ValueError("Ukuran filter harus berupa bilangan ganjil positif.")
    padded = _pad(source, (size, size), padding)
    output = np.empty_like(source, dtype=float)
    operations = {"median": np.median, "max": np.max, "min": np.min}
    if operation not in operations:
        raise ValueError(f"Operasi filter tidak dikenal: {operation}")

    reducer = operations[operation]
    for row in range(source.shape[0]):
        for col in range(source.shape[1]):
            window = padded[row : row + size, col : col + size]
            output[row, col] = reducer(window)
    return apply_rounding(output, rounding)


def explain_pixel(
    image: np.ndarray,
    row: int,
    col: int,
    operation: Literal["box", "weighted", "median", "max", "min", "convolution"],
    padding: PaddingMode = "constant",
    rounding: RoundingMode = "none",
    convolution_kernel: np.ndarray = CONVOLUTION_KERNEL,
) -> PixelExplanation:
    source = _validate_image(image)
    if not (0 <= row < source.shape[0] and 0 <= col < source.shape[1]):
        raise IndexError("Koordinat piksel berada di luar citra.")

    kernels = {
        "box": (BOX_KERNEL, False),
        "weighted": (WEIGHTED_KERNEL, False),
        "convolution": (_validate_kernel(convolution_kernel), True),
    }
    if operation in kernels:
        kernel, should_flip = kernels[operation]
        used = np.flip(kernel, axis=(0, 1)) if should_flip else kernel
        padded = _pad(source, used.shape, padding)
        neighborhood = padded[row : row + used.shape[0], col : col + used.shape[1]]
        products = neighborhood * used
        raw = float(np.sum(products))
        return PixelExplanation(neighborhood, used, products, raw, apply_rounding(raw, rounding))

    if operation not in {"median", "max", "min"}:
        raise ValueError(f"Operasi filter tidak dikenal: {operation}")
    padded = _pad(source, (3, 3), padding)
    neighborhood = padded[row : row + 3, col : col + 3]
    reducers = {"median": np.median, "max": np.max, "min": np.min}
    raw = float(reducers[operation](neighborhood))
    return PixelExplanation(neighborhood, None, None, raw, apply_rounding(raw, rounding))


def calculate_all(
    image: np.ndarray,
    padding: PaddingMode = "constant",
    rounding: RoundingMode = "none",
    convolution_kernel: np.ndarray = CONVOLUTION_KERNEL,
) -> dict[str, np.ndarray]:
    return {
        "Box filter": linear_filter(image, BOX_KERNEL, padding, rounding),
        "Weighted average": linear_filter(image, WEIGHTED_KERNEL, padding, rounding),
        "Median filter": order_filter(image, "median", 3, padding, rounding),
        "Max filter": order_filter(image, "max", 3, padding, rounding),
        "Min filter": order_filter(image, "min", 3, padding, rounding),
        "Konvolusi": linear_filter(
            image, convolution_kernel, padding, rounding, convolution=True
        ),
    }
