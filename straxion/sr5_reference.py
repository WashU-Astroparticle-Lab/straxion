"""Preparation and verification of the SR5-DM absolute-phase reference curves."""

import hashlib
import io
import os
from pathlib import Path
import tempfile

import numpy as np

from .calibration import average_maps
from .sr5 import SCAN_ROLES, scan_digest

REFERENCE_FORMAT = "sr5-dm-absolute-phase-v1"


def sr5_dm_scan_files(scan_root, set_timestamp):
    """Return the five standard a0p39 scan paths for a correction set."""
    stamp = int(set_timestamp)
    folder = Path(scan_root) / f"SR5_set-{stamp}"
    return {
        role: str(folder / f"{'' if role == 'fres' else 'iq_'}{role}_a0p39-{stamp}.npy")
        for role in SCAN_ROLES
    }


def prepare_sr5_dm_reference(scan_root, output_path, *, n_channels=41, n_grid=2000):
    """Freeze one equal-weight absolute-phase median per science channel.

    Select all standard a0p39 correction sets in scan_root. Only the science
    prefix of each sweep contributes. The NPZ includes the contributing set
    timestamps, scan content identities and the per-channel normalization phases.
    """
    from .processor.sr5 import SR5DxRecords

    if not 1 <= n_channels <= 41:
        raise ValueError("Expected a science prefix of 1 to 41 channels")
    scans = []
    for folder in Path(scan_root).glob("SR5_set-*"):
        if folder.is_dir() and any(folder.glob("*_a0p39-*.npy")):
            scans.append(int(folder.name.removeprefix("SR5_set-")))
    if not scans:
        raise ValueError(f"No SR5-DM a0p39 correction sets in {scan_root}")
    stamps = sorted(scans)
    tables, operating_phases, hashes = [], [], []
    for stamp in stamps:
        files = sr5_dm_scan_files(scan_root, stamp)
        digest = scan_digest(files)
        fres = np.load(files["fres"], allow_pickle=False)
        if fres.ndim != 1 or len(fres) < n_channels or not np.all(np.isfinite(fres[:n_channels])):
            raise ValueError(f"Invalid science frequencies in set {stamp}")
        p = SR5DxRecords()
        p.config = dict(
            sr5_scan_files=files,
            sr5_science_channels=n_channels,
            sr5_fres_requested=fres,
            sr5_fres=fres,
            widescan_resolution=1000.0,
            cable_correction_polyfit_order=5,
        )
        p._setup_iq_correction_and_calibration()
        p._setup_frequency_interpolation_models()
        if scan_digest(files) != digest:
            raise ValueError(f"Scan changed during reference preparation: {stamp}")
        hashes.append(digest)
        operating_phases.append(p.thetas_at_fres)
        tables.append(
            [
                (x + theta, f)
                for x, theta, f in zip(p.interp_x_data, p.thetas_at_fres, p.interp_y_data)
            ]
        )

    anchors = np.median(operating_phases, axis=0)
    for table in tables:
        for ch, (theta, freq) in enumerate(table):
            anchor = anchors[ch]
            if not theta[0] < anchor < theta[-1]:
                raise ValueError(f"No common reference phase for channel {ch}")
            fref = np.interp(anchor, theta, freq)
            table[ch] = (theta - anchor, (freq - fref) / fref)
    median = average_maps(tables, n_grid)
    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file without overwriting an existing frozen reference.
    with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
        staged = Path(temporary) / "reference.npz"
        np.savez(
            staged,
            format=REFERENCE_FORMAT,
            theta=median["x"] + anchors[:, None],
            fractional_frequency=median["y_med"],
            anchor_phase=anchors,
            set_timestamps=stamps,
            scan_sha256=hashes,
        )
        os.link(staged, dest)
    return dest


def load_sr5_reference(path, expected, scan_hash, n_channels):
    """Read exactly the pinned bytes and require membership of the assigned scan."""
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("SR5 reference changed after it was pinned")
    with np.load(io.BytesIO(content), allow_pickle=False) as data:
        if data["format"].item() != REFERENCE_FORMAT:
            raise ValueError("Expected an SR5 absolute-phase reference")
        if scan_hash not in data["scan_sha256"]:
            raise ValueError("Acquisition scan is absent from this SR5-DM reference")
        theta, y = data["theta"], data["fractional_frequency"]
    if (
        theta.ndim != 2
        or theta.shape != y.shape
        or len(theta) != n_channels
        or theta.shape[1] < 2
        or not np.all(np.isfinite(theta))
        or not np.all(np.isfinite(y))
        or not np.all(np.diff(theta, axis=1) > 0)
        or np.any(y <= -1)
    ):
        raise ValueError("Invalid SR5 reference curves or science-channel count")
    return theta, y
