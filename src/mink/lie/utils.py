import numpy as np


def get_epsilon(dtype: np.dtype) -> float:
    return {
        np.dtype("float32"): 1e-5,
        np.dtype("float64"): 1e-10,
    }[dtype]


def skew(x: np.ndarray) -> np.ndarray:
    assert x.shape == (3,)
    wx, wy, wz = x
    return np.array(
        [
            [0.0, -wz, wy],
            [wz, 0.0, -wx],
            [-wy, wx, 0.0],
        ],
        dtype=x.dtype,
    )


def orthogonal_basis(d: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Return two orthonormal rows orthogonal to the unit vector `d`.

    They are a fixed basis orthogonal to the unit vector `axis`, moved by the smallest
    rotation from `axis` to `d`. The rows therefore change continuously with `d`,
    except where `d` is opposite to `axis`.
    """
    basis = np.linalg.svd(axis[None])[2][1:]
    scale = max(1.0 + axis @ d, get_epsilon(d.dtype))
    return basis - np.outer(basis @ d, axis + d) / scale
