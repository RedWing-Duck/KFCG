# Data card — Test F measured-noise trace

The noise used by Test F (`kfcg/exp_f.py`) is **real recorded sensor
noise**, kept locally in this directory as `monado_gyro_axis.npy`
(float64, 1,500,000 samples, 12 MB). The .npy is a local data file and
is **not committed to git**; reproduce it with

```
python3 -m kfcg.fetch_monado
```

## Source

- **Dataset:** Monado SLAM Datasets, Hugging Face
  [`collabora/monado-slam-datasets`](https://huggingface.co/datasets/collabora/monado-slam-datasets)
- **Sequence:** `MOC13_imustatic` (folder `MO_odyssey_plus/MOC_calibration`)
  — the dataset's stationary IMU recording, made for Allan-variance
  characterisation: the headset sits still for the whole recording, so
  its gyroscope output is sensor noise (plus bias), with no motion signal.
- **Device:** Samsung Odyssey+ VR headset (IMU sampled at a nominal
  1,000 Hz).
- **Member used:** `MOC13_imustatic/mav0/imu0/data.raw.csv`
  (timestamp [ns], gyro x/y/z [rad/s], accel x/y/z [m/s²]).
- **Download URL:**
  https://huggingface.co/datasets/collabora/monado-slam-datasets/resolve/main/M_monado_datasets/MO_odyssey_plus/MOC_calibration/MOC13_imustatic.zip

## Extraction

The full sequence archive is 3.27 GB, almost all camera images, and
the IMU csv is 16.7 GB uncompressed. Only a stationary segment is
needed, so `kfcg/fetch_monado.py` downloads **only the prefix of the
IMU member** (~50 MB) by HTTP range requests against the zip
(central directory → local header → partial deflate stream) and stops
once the segment below is complete. The full archive is never
downloaded. (The smaller calibration sequence `MOC02_imucalib_1` was
tried first and rejected: it is 47 s long and the device is being
rotated throughout — no stationary segment of usable length.)

- **Segment:** samples 1,200,000–2,699,999 (0-based data rows of
  `data.raw.csv`), i.e. ≈1,200–2,700 s into the recording at the
  nominal rate, chosen *before* any filtering experiment was run,
  because the early recording shows warm-up drift in this channel
  (10 s rolling-variance max/min ratio 1.62 in samples 200k–800k,
  vs ≈1.04 in the chosen segment).
- **Axis:** gyro **y** (`w_RS_S_y`), the axis with the largest variance
  in this recording (2.38e-4 (rad/s)², vs ≈4e-6 on x and z).
- **Sample rate:** nominal 1,000 Hz; the recorded timestamps jitter
  around 1 ms steps (median step 0.995 ms). The experiment treats the
  sample index as time on the nominal 1 kHz grid.
- **Content:** raw samples as recorded (bias included). Test F
  subtracts the segment mean (+0.02854 rad/s) before use. In the
  segment the channel is dominated by a narrowband tone near 400 Hz
  (≈97% of power in 300–450 Hz) — real device behaviour, and precisely
  the kind of coloured, non-white noise a stress test wants.

## License

**CC BY 4.0.** Attribution: Monado SLAM Datasets, Collabora / Computer
Vision Group, TU Munich (de Mayo & Cremers et al., *The Monado SLAM
Dataset for Egocentric Visual-Inertial Tracking*, arXiv:2508.00088).
Use for any purpose is permitted under the license with attribution.
