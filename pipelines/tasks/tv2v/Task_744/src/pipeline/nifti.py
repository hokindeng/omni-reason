from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

DTYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}


def read_nifti(path: Path) -> np.ndarray:
    data = gzip.open(path, "rb").read()
    if struct.unpack_from("<I", data)[0] == 348:
        endian = "<"
    elif struct.unpack_from(">I", data)[0] == 348:
        endian = ">"
    else:
        raise ValueError(f"not NIfTI-1: {path}")
    dim = struct.unpack_from(endian + "8h", data, 40)
    shape = tuple(dim[1 : dim[0] + 1])
    datatype = struct.unpack_from(endian + "h", data, 70)[0]
    if datatype not in DTYPES:
        raise ValueError(f"unsupported NIfTI datatype {datatype}: {path}")
    offset = int(struct.unpack_from(endian + "f", data, 108)[0])
    array = np.frombuffer(data, dtype=np.dtype(endian + DTYPES[datatype]), offset=offset, count=int(np.prod(shape)))
    return array.reshape(shape, order="F")
