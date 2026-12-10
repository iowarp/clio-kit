"""Reading a volume file's size before it is loaded, and writing a label volume.

Standard library only for the size; the writer takes a NumPy array from its caller.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any

_NRRD_BYTES = {
    "signed char": 1, "int8": 1, "int8_t": 1, "uchar": 1, "unsigned char": 1,
    "uint8": 1, "uint8_t": 1, "short": 2, "short int": 2, "signed short": 2,
    "signed short int": 2, "int16": 2, "int16_t": 2, "ushort": 2,
    "unsigned short": 2, "unsigned short int": 2, "uint16": 2, "uint16_t": 2,
    "int": 4, "signed int": 4, "int32": 4, "int32_t": 4, "uint": 4,
    "unsigned int": 4, "uint32": 4, "uint32_t": 4, "longlong": 8, "long long": 8,
    "long long int": 8, "signed long long": 8, "signed long long int": 8,
    "int64": 8, "int64_t": 8, "ulonglong": 8, "unsigned long long": 8,
    "unsigned long long int": 8, "uint64": 8, "uint64_t": 8, "float": 4,
    "double": 8,
}  # fmt: skip


def nrrd_header(path: str | os.PathLike[str]) -> dict[str, str]:
    """The fields of an NRRD header, lower-cased names to raw values."""
    fields: dict[str, str] = {}
    with open(path, "rb") as handle:
        if not handle.readline().startswith(b"NRRD"):
            raise ValueError("not an NRRD file")
        for raw in handle:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line:
                break
            if line.startswith("#"):
                continue
            if ":=" in line:
                name, _, value = line.partition(":=")
                fields[name.strip()] = value
            elif ":" in line:
                name, _, value = line.partition(":")
                fields[name.strip().lower()] = value.strip()
    return fields


def expected_bytes(path: str | os.PathLike[str]) -> tuple[int, str]:
    """How large the volume is once loaded, and how that figure was reached.

    An NRRD header says it exactly. For any other file or a folder the size on
    disk stands in, which is low for a compressed file; the text says which.
    """
    target = Path(path)
    if target.is_dir():
        total = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
        return total, "the folder's size on disk"
    if target.suffix.lower() in (".nrrd", ".nhdr"):
        try:
            fields = nrrd_header(target)
            count = 1
            for size in fields["sizes"].split():
                count *= int(size)
            return count * _NRRD_BYTES[fields["type"].lower()], "its header"
        except (KeyError, ValueError, OSError):
            pass
    return target.stat().st_size, "its size on disk (more once decompressed)"


def write_label_volume(
    path: str | os.PathLike[str],
    labels: Any,
    *,
    spacing_directions: list[list[float]],
    origin: list[float],
    segments: dict[int, str],
) -> None:
    """Write integer labels indexed x, y, z as an NRRD label volume.

    The header carries the voxel spacing as space directions, the origin, and
    the segment names as a ``segments`` field: a JSON object from each label
    value to its name. Label 0 is background and is not listed.
    """
    kind = {"uint8": "uint8", "uint16": "uint16"}[str(labels.dtype)]
    sizes = " ".join(str(n) for n in labels.shape)

    def vector(values: list[float]) -> str:
        return "(" + ",".join(repr(float(v)) for v in values) + ")"

    header = [
        "NRRD0005",
        "# A label volume: integer labels, x y z order.",
        f"type: {kind}",
        "dimension: 3",
        "space dimension: 3",
        f"sizes: {sizes}",
        "space directions: " + " ".join(vector(row) for row in spacing_directions),
        "kinds: domain domain domain",
        "endian: little",
        "encoding: gzip",
        f"space origin: {vector(origin)}",
        'space units: "mm" "mm" "mm"',
        "segments:=" + json.dumps({str(k): v for k, v in sorted(segments.items())}),
        "",
        "",
    ]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with open(partial, "wb") as handle:
        handle.write("\n".join(header).encode("utf-8"))
        with gzip.GzipFile(fileobj=handle, mode="wb", compresslevel=1) as packed:
            packed.write(labels.astype("<" + labels.dtype.str[1:]).tobytes(order="F"))
    os.replace(partial, target)
