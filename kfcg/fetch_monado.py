#!/usr/bin/env python3
"""Fetch the measured-noise trace used by Test F (kfcg/exp_f.py).

Source: the Monado SLAM Datasets (Collabora / TU Munich), Hugging Face
dataset ``collabora/monado-slam-datasets``, CC BY 4.0.  The sequence is
``MOC13_imustatic`` (Samsung Odyssey+), the dataset's stationary
Allan-variance recording: a headset sitting still, so its gyroscope
output is pure sensor noise.

The sequence archive is 3.27 GB, almost all of it camera images.  The
IMU stream ``mav0/imu0/data.raw.csv`` (16.7 GB uncompressed) is the
archive's only large member, and a stationary segment near the start of
the recording is all Test F needs -- so this script downloads *only the
prefix of that one member*, using HTTP range requests against the zip:
end-of-central-directory, central directory, local header, then the
first ~50 MB of the member's deflate stream, decompressed on the fly
until the wanted segment is complete.  Total download ~50 MB.

It writes the raw samples of ONE gyro axis (y, ``w_RS_S_y`` -- the axis
with the largest variance in this recording) for samples
1,200,000..2,699,999 (0-based, nominal 1,000 Hz) as float64 to
``data/monado_gyro_axis.npy`` next to the repository root.  The .npy is
a local data file; it is not committed to git.  See data/DATA-CARD.md.

Usage:  python3 -m kfcg.fetch_monado [--out PATH]
"""

import argparse
import io
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

import numpy as np

DATASET_URL = (
    "https://huggingface.co/datasets/collabora/monado-slam-datasets/"
    "resolve/main/M_monado_datasets/MO_odyssey_plus/MOC_calibration/"
    "MOC13_imustatic.zip"
)
MEMBER = "MOC13_imustatic/mav0/imu0/data.raw.csv"
SEG_START = 1_200_000          # first sample kept (0-based, data rows)
SEG_END = 2_700_000            # one past the last sample kept
AXIS_COL = 2                   # w_RS_S_y (0=timestamp, 1..3=gyro, 4..6=accel)
MAX_COMPRESSED = 96 * 1024 * 1024   # hard cap on bytes downloaded


def _fetch_range(url, start, end, retries=4):
    """Inclusive byte range [start, end] of the remote file."""
    last = None
    for _ in range(retries):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            last = RuntimeError(f"short read: {len(data)} != {end - start + 1}")
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            last = exc
    raise last


def _total_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def _central_directory(url, size):
    """Return {name: dict(method, csz, usz, lho)} for the remote zip."""
    tail = _fetch_range(url, max(0, size - 1_000_000), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("end-of-central-directory not found")
    (_, _, _, _, nent, cd_size, cd_off, _) = struct.unpack(
        "<IHHHHIIH", tail[i:i + 22])
    if nent == 0xFFFF or cd_off == 0xFFFFFFFF:  # zip64
        loc = tail[i - 20:i]
        if loc[:4] != b"PK\x06\x07":
            raise RuntimeError("zip64 locator not found")
        z64_off = struct.unpack("<Q", loc[8:16])[0]
        z64 = _fetch_range(url, z64_off, z64_off + 55)
        vals = struct.unpack("<IQHHIIQQQQ", z64[:56])
        nent, cd_size, cd_off = vals[8], vals[10], vals[11]
    cd = _fetch_range(url, cd_off, cd_off + cd_size - 1)
    entries = {}
    pos = 0
    while pos < len(cd):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            raise RuntimeError(f"bad central-directory signature at {pos}")
        (_vm, _vn, _flags, method, _mt, _md, _crc, csz, usz, nl, el, cl,
         _disk, _ia, _ea, lho) = struct.unpack(
            "<HHHHHHIIIHHHHHII", cd[pos + 4:pos + 46])
        name = cd[pos + 46:pos + 46 + nl].decode()
        extra = cd[pos + 46 + nl:pos + 46 + nl + el]
        if usz == 0xFFFFFFFF or csz == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            j = 0
            while j + 4 <= len(extra):
                tag, ln = struct.unpack("<HH", extra[j:j + 4])
                if tag == 0x0001:
                    k = j + 4
                    if usz == 0xFFFFFFFF:
                        usz = struct.unpack("<Q", extra[k:k + 8])[0]; k += 8
                    if csz == 0xFFFFFFFF:
                        csz = struct.unpack("<Q", extra[k:k + 8])[0]; k += 8
                    if lho == 0xFFFFFFFF:
                        lho = struct.unpack("<Q", extra[k:k + 8])[0]; k += 8
                    break
                j += 4 + ln
        entries[name] = dict(method=method, csz=csz, usz=usz, lho=lho)
        pos += 46 + nl + el + cl
    return entries


def fetch_segment(url=DATASET_URL):
    """Download the prefix of the IMU member; return the raw axis segment."""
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
    return d[SEG_START:SEG_END, AXIS_COL].astype(np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--out", default=str(root / "data" / "monado_gyro_axis.npy"))
    args = ap.parse_args(argv)
    seg = fetch_segment()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, seg)
    eta = seg - seg.mean()
    print(f"wrote {out}: {len(seg)} samples, mean {seg.mean():+.5f}, "
          f"var {eta.var():.6e}, lag-1 {np.corrcoef(eta[:-1], eta[1:])[0, 1]:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
