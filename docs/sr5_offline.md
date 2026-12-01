# SR5-DM offline processing

Prepare one immutable reference from the completed a0p39 scan collection. Install the
SR5 extra (`pip install '.[sr5]'`) to process native CRS Zarr groups. The input
layout is `iq_collection/SR5_set-<timestamp>/{fres,iq_fine_f,iq_fine_z,iq_wide_f,iq_wide_z}_a0p39-<timestamp>.npy`.
Standard a0p39 sets contribute once each across the full run; a0p5, temperature,
and power sweeps are excluded. The science prefix defaults to channels 0–40.

```python
from pathlib import Path
import straxion

scans = Path("/data/iq_collection")
reference = straxion.prepare_sr5_dm_reference(scans, "/data/calibration/sr5_dm.npz")
```

For each completed acquisition, use its actual group path and the corresponding DAQ
correction-set timestamp. Reuse the same frozen file across acquisitions. Here the
acquisition and correction set have different timestamps.

```python
run_id = "1700000060"
st = straxion.qualiphide_sr5_offline(
    group_path=f"/data/timestreams-1700000000.zarr/ts_38kHz-{run_id}",
    scan_files=straxion.sr5_dm_scan_files(scans, 1700000000),
    reference_path=reference,
    output_folder="/data/sr5_offline/strax_data",
)
st.make(run_id, "hit_classification")
```

For each channel, preparation corrects the fine sweep with its own wide scan and
fits its IQ circle. Each sweep's last point specifies angle zero. At the median
operating phase of the contributing scans, normalize each frequency curve to
one. The reference is their pointwise median on 2,000 common phase points.

Offline records use the associated scan's IQ geometry, correct the waveform gain
at the acquisition's actual tone, and interpolate the operating phase at that
tone in the fine sweep. For a measured phase excursion Δθ, records use
`dx = [F(θop + Δθ) − F(θop)] / F(θop)`. There is no time smoothing. Baseline
subtraction, filtering, native sample timing and classification follow the
existing SR5 chain. An operating point outside the reference raises an error.
A record with samples beyond the shared phase range carries `dx_extrapolated=True`;
those samples use the records interpolator's linear extrapolation.

The offline default is the bundled set of 41 SR5-DM templates, used for pulse
injection and classification. Online processing retains its explicit template
selection. Reference, assigned scan, acquisition metadata and template content
enter the calibrated-record lineage. To select a different set of scans, prepare
a new reference file. Its NPZ includes the contributing timestamps and digests.
