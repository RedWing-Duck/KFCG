#!/usr/bin/env python3
"""Fetch the x and z gyro axes of the Test F trace, for Test G.

Same source, same segment, same technique as ``kfcg/fetch_monado.py``:
the Monado SLAM Datasets (Collabora / TU Munich), Hugging Face dataset
``collabora/monado-slam-datasets``, CC BY 4.0, sequence
``MOC13_imustatic`` (Samsung Odyssey+ sitting still).  Test F extracted
only the gyro **y** axis; Test G needs all three gyro axes over the
*same* sample range 1,200,000..2,699,999 (0-based data rows of
``mav0/imu0/data.raw.csv``), so this script re-downloads the same
~50 MB prefix of the IMU member by HTTP range requests against the zip
(central directory -> local header -> partial deflate stream) and
parses columns 1, 2, 3 (gyro x, y, z) with the same ``np.loadtxt``
call the original fetch used.

Sanity gate: the re-extracted y column must match the existing
``data/monado_gyro_axis.npy`` **bit-for-bit**.  If it does not, the
script raises and writes nothing -- a parsing drift must never be
papered over by saving the other two axes anyway.

It writes ``data/monado_gyro_axis_x.npy`` and
``data/monado_gyro_axis_z.npy`` (float64, 1,500,000 samples each).
The .npy files are local data files; they are not committed to git.
See data/DATA-CARD.md.

Usage:  python3 -m kfcg.fetch_monado_axes
"""

import io
import sys
import zlib
from pathlib import Path

import numpy as np

from .fetch_monado import (
    DATASET_URL,
    MAX_COMPRESSED,
    MEMBER,
    SEG_END,
    SEG_START,
    _central_directory,
    _fetch_range,
    _total_size,
)

GYRO_COLS = {"x": 1, "y": 2, "z": 3}   # 0=timestamp, 1..3=gyro, 4..6=accel


def fetch_axes(url=DATASET_URL):
    """Download the prefix of the IMU member; return (segments, bytes).

    segments maps axis letter -> float64 array of the segment samples,
    parsed exactly as fetch_monado.fetch_segment parses its axis."""
    size = _total_size(url)
    entries = _central_directory(url, size)
    if MEMBER not in entries:
        raise RuntimeError(f"member {MEMBER} not in archive; got {list(entries)}")
    e = entries[MEMBER]
    if e["method"] != 8:
        raise RuntimeError(f"expected deflate member, got method {e['method']}")
    lh = _fetch_range(url, e["lho"], e["lho"] + 4095)
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError("bad local header")
    import struct
    nl, el = struct.unpack("<HH", lh[26:30])
    p = e["lho"] + 30 + nl + el

    need_newlines = SEG_END + 2          # header line + SEG_END data rows + slack
    dec = zlib.decompressobj(-15)
    buf = bytearray()
    fetched = 0
    chunk = 8 * 1024 * 1024
    while buf.count(b"\n") < need_newlines:
        if fetched >= MAX_COMPRESSED:
            raise RuntimeError("compressed-byte cap reached before segment complete")
        data = _fetch_range(url, p, p + chunk - 1)
        p += chunk
        fetched += len(data)
        buf += dec.decompress(data)
    print(f"downloaded {fetched / 1e6:.0f} MB compressed "
          f"(archive total {size / 1e9:.2f} GB) -> {len(buf) / 1e6:.0f} MB text")
    d = np.loadtxt(io.BytesIO(bytes(buf)), delimiter=",", skiprows=1,
                   max_rows=SEG_END)
    if len(d) < SEG_END:
        raise RuntimeError(f"only {len(d)} rows decoded, need {SEG_END}")
    segs = {ax: d[SEG_START:SEG_END, col].astype(np.float64)
            for ax, col in GYRO_COLS.items()}
    return segs, fetched


def axis_stats(seg):
    eta = seg - seg.mean()
    return (f"mean {seg.mean():+.5f}, var {eta.var():.6e}, "
            f"lag-1 {np.corrcoef(eta[:-1], eta[1:])[0, 1]:+.4f}")


def main(argv=None):
    root = Path(__file__).resolve().parent.parent
    y_path = root / "data" / "monado_gyro_axis.npy"
    if not y_path.exists():
        raise SystemExit(
            f"{y_path} not found -- run `python3 -m kfcg.fetch_monado` "
            "first; the y axis is the bit-for-bit reference for this fetch.")
    y_ref = np.load(y_path)

    segs, fetched = fetch_axes()

    if not np.array_equal(segs["y"], y_ref):
        n_diff = int(np.count_nonzero(segs["y"] != y_ref))
        raise SystemExit(
            f"ABORT: re-extracted y axis differs from {y_path} at "
            f"{n_diff} of {len(y_ref)} samples -- column parsing is not "
            "reproducing Test F's extraction, so nothing was written.")
    print(f"y axis verified bit-for-bit against {y_path} "
          f"({len(y_ref)} samples)")

    for ax in ("x", "z"):
        out = root / "data" / f"monado_gyro_axis_{ax}.npy"
        np.save(out, segs[ax])
        print(f"wrote {out}: {len(segs[ax])} samples, {axis_stats(segs[ax])}")
    print(f"total downloaded for this fetch: {fetched} bytes "
          f"({fetched / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
