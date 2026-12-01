"""SR5 adapters for the existing offline processing chain."""

import numpy as np
import strax
from immutabledict import immutabledict

from ..plugins.raw_records import QUALIPHIDETHzReader
from ..plugins.records import DxRecords
from ..plugins.truth import Truth
from ..sr5 import open_acquisition


def _science_records(raw_records, n_channels):
    """Keep the science prefix as a view, without copying full waveforms."""
    science = raw_records[:n_channels]
    if not np.array_equal(science["channel"], np.arange(n_channels)):
        raise ValueError("SR5 raw records must contain the science channels in order from zero")
    return science


@strax.takes_config(
    strax.Option("sr5_group_path", type=str, track=False),
    strax.Option("sr5_metadata_sha256", type=str),
    strax.Option("sr5_start_ns", type=int),
    strax.Option("fs", type=(int, float)),
    strax.Option("record_length", type=int),
)
class SR5RawRecords(QUALIPHIDETHzReader):
    """Read all samples and all acquired tones into normalized float32 S21 I/Q.

    Storage chunks are copied in blocks into the final record arrays. They do
    not become separate runs or separate processing chunks.
    """

    __version__ = "0.1.0"
    takes_config = immutabledict(
        {
            key: value
            for key, value in QUALIPHIDETHzReader.takes_config.items()
            if key not in ("daq_input_dir", "fs", "record_length")
        }
    )

    def infer_dtype(self):
        dtype = super().infer_dtype()
        for i, field in enumerate(dtype):
            if isinstance(field[0], tuple) and field[0][1] in ("data_i", "data_q"):
                name = field[0][1]
                dtype[i] = (("Normalized S21 " + name[-1].upper(), name), *field[1:])
        return dtype

    def compute(self):
        group, metadata, digest = open_acquisition(self.config["sr5_group_path"])
        if digest != self.config["sr5_metadata_sha256"]:
            raise ValueError("Zarr metadata changed after lineage creation")
        z = group["z"]
        _, channels, samples = z.shape
        results = np.zeros(channels, dtype=self.dtype)
        start = self.config["sr5_start_ns"]
        end = start + int(samples * metadata["dt"] * 10**9)
        results["time"], results["endtime"] = start, end
        results["dt"], results["length"] = self.dt, samples
        results["channel"] = np.arange(channels)
        scale = np.asarray(metadata["counts_to_s21"])[:, None]
        block_size = z.chunk_layout.read_chunk.shape[-1]
        for left in range(0, samples, block_size):
            right = min(left + block_size, samples)
            block = z[:, :, left:right].read().result()
            results["data_i"][:, left:right] = block[0] * scale
            results["data_q"][:, left:right] = block[1] * scale
        return self.chunk(start=start, end=end, data=results)


@strax.takes_config(
    strax.Option("sr5_scan_files", type=dict, track=False),
    strax.Option("sr5_fres", type=tuple),
    strax.Option("sr5_fres_requested", type=tuple),
    strax.Option("sr5_science_channels", type=int),
)
class SR5DxRecords(DxRecords):
    """Calibrate only the science prefix using explicitly supplied scan files."""

    __version__ = "0.2.0"
    takes_config = immutabledict(
        {
            key: value
            for key, value in DxRecords.takes_config.items()
            if key not in (
                "iq_finescan_dir",
                "iq_widescan_dir",
                "resonant_frequency_dir",
                "iq_finescan_filename",
                "iq_widescan_filename",
                "resonant_frequency_filename",
            )
        }
    )

    def _load_correction_files(self):
        arrays = {
            role: np.load(path, allow_pickle=False)
            for role, path in self.config["sr5_scan_files"].items()
        }
        requested = np.asarray(self.config["sr5_fres_requested"])
        n = self.config["sr5_science_channels"]
        scan_fres = arrays["fres"]
        if (
            scan_fres.ndim != 1
            or len(scan_fres) not in (n, len(requested))
            or not np.array_equal(scan_fres[:n], requested[:n])
        ):
            raise ValueError("Scan fres does not match the acquisition's fres_requested")
        self.fres = np.asarray(self.config["sr5_fres"][:n], dtype=np.float64)
        for kind in ("fine", "wide"):
            f, z = arrays[f"{kind}_f"], arrays[f"{kind}_z"]
            if f.ndim != 2 or f.shape != z.shape or f.shape[0] not in (n, len(requested)):
                raise ValueError(f"Invalid {kind} scan shape")
            f, z = f[:n], z[:n]
            if not np.all(np.isfinite(f)) or not np.all(np.isfinite(z)):
                raise ValueError(f"Invalid {kind} science scan: nonfinite values")
            if not np.all((self.fres >= f.min(axis=1)) & (self.fres <= f.max(axis=1))):
                raise ValueError(f"Actual tone frequencies lie outside the {kind} scan")
            setattr(self, f"{kind}_f", f)
            setattr(self, f"{kind}_z", z)

    def compute(self, raw_records, truth):
        science = _science_records(raw_records, self.config["sr5_science_channels"])
        return super().compute(science, truth)


@strax.takes_config(strax.Option("sr5_science_channels", type=int))
class SR5Truth(Truth):
    """Restrict simulated pulse injection to the same science channels as records."""

    __version__ = "0.1.0"

    def compute(self, raw_records):
        science = _science_records(raw_records, self.config["sr5_science_channels"])
        return super().compute(science)


@strax.takes_config(
    strax.Option("sr5_reference_path", type=str, track=False),
    strax.Option("sr5_reference_sha256", type=str),
)
class SR5OfflineRecords(SR5DxRecords):
    """Evaluate the run-wide reference at the acquisition's operating phase."""

    __version__ = "0.1.0"

    def _load_correction_files(self):
        super()._load_correction_files()
        # Fit the same gain and IQ geometry used to build the reference. The
        # waveform gain and operating phase are evaluated at the actual tone.
        self.fres = np.asarray(self.config["sr5_fres_requested"][: len(self.fres)], dtype=float)

    def _setup_frequency_interpolation_models(self):
        from ..sr5 import scan_digest
        from ..sr5_reference import load_sr5_reference

        if scan_digest(self.config["sr5_scan_files"]) != self.config["scan_calibration_sha256"]:
            raise ValueError("SR5 scan changed during offline records setup")
        theta, shape = load_sr5_reference(
            self.config["sr5_reference_path"],
            self.config["sr5_reference_sha256"],
            self.config["scan_calibration_sha256"],
            len(self.fres),
        )
        actual = np.asarray(self.config["sr5_fres"][: len(self.fres)], dtype=np.float64)
        self.thetas_at_fres = np.empty_like(actual)
        self.interp_x_data, self.interp_y_data = [], []
        self.interpolated_freqs = actual.copy()
        for ch, tone in enumerate(actual):
            order = np.argsort(self.fine_f[ch])
            freq = self.fine_f[ch, order]
            if np.any(np.diff(freq) <= 0):
                raise ValueError(f"Duplicate fine-scan frequencies on channel {ch}")
            angle = np.unwrap(self.fine_z_corrected[ch, order].real)
            operating = np.interp(tone, freq, angle) % (2 * np.pi)
            if not theta[ch, 0] <= operating <= theta[ch, -1]:
                raise ValueError(f"Operating phase outside reference on channel {ch}")
            self.thetas_at_fres[ch] = operating
            pivot = np.interp(operating, theta[ch], shape[ch])
            # DxRecords.compute linearly interpolates f, then forms (f-f0)/f0.
            self.interp_x_data.append(theta[ch] - operating)
            self.interp_y_data.append(tone * (1 + (shape[ch] - pivot) / (1 + pivot)))
        offset = actual - self.fres
        self.i_model_vals = np.array([model(d) for model, d in zip(self.i_models, offset)])
        self.q_model_vals = np.array([model(d) for model, d in zip(self.q_models, offset)])
        self.iq_centers_real = self.iq_centers.real
        self.iq_centers_imag = self.iq_centers.imag

    def infer_dtype(self):
        return np.dtype(
            super().infer_dtype().descr
            + [(("At least one sample outside the shared phase range", "dx_extrapolated"), "?")]
        )

    def compute(self, raw_records, truth):
        records = super().compute(raw_records, truth)
        for record in records:
            grid = self.interp_x_data[record["channel"]]
            phase = record["data_dtheta"][: record["length"]]
            record["dx_extrapolated"] = np.any((phase < grid[0]) | (phase > grid[-1]))
        return records
