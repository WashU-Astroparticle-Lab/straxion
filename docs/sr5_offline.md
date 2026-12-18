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

## Low-energy photon quality

`qualiphide_sr5_offline` enables two independent, tracked cuts on all channels.
For reconstructed energy `E = 49.64 * best_aOF` in meV, **below 70 meV**
both conditions must hold in addition to the existing photon selection.

- `photon_energy_chi2` requires `best_chi2 < 1.4 + 0.75 * (E / 70)**2`.
- `photon_peak_delay` requires **−10 < signed delay < +40 samples**.
  The fitted peak is the channel template peak sample plus `best_OF_shift`.
  Find the first maximum of the three-sample moving average from 100 samples
  before that peak through 100 samples after it, inclusive. Subtract the
  fitted peak index. A delay of −10 or +40 fails, as does an incomplete or
  nonfinite window.
  This calculation needs the aligned hits, since the saved global peak can
  occur outside the search window.

At and above 70 meV neither additional condition applies. The existing
lower chi-squared bound and amplitude consistency requirement still apply.
To recover the amplitude-only release (0.7.0), pass
`config={"photon_energy_chi2": False, "photon_peak_delay": False}`.
Other contexts leave both new options off by default. Each switch changes
the classification, match and substrate event keys without changing hits or noise.

## Amplitude consistency cut

`DxHitClassification` rejects photon candidates with unusually large moving-average
peaks by default, for every channel in both coincidence modes. To restore
the selection before 0.7.0, also disable `photon_amplitude_consistency`
in the configuration above. Changing the option changes the classification,
match and substrate event keys. The hits and noise keys stay the same.

For the nominal SR5 moving average (three samples), define both quantities in
meV using the analysis convention of 49.64 meV per template unit. This leaves
the 49.62 meV simulation calibration unchanged.

```python
ma = hits["amplitude_moving_average"].astype(float) * (49.64 / 1.54e-6)
of = hits["best_aOF"].astype(float) * 49.64
reject = (ma - of > 25.0) & (ma > 2.0 * of)
```

Equality on either boundary passes. Nonfinite estimates fail. To apply the
same cut to an existing classification array without changing stored flags:

```python
accepted = hits["is_photon_candidate"] & straxion.photon_amplitude_consistent(
    hits["amplitude_moving_average"], hits["best_aOF"]
)
```

The cut has no upper energy gate. Check acceptance separately outside the
7–70 meV reconstructed energy range used for the SR5 injection study. Use
the same selection for data, efficiency and the background model.

## Pulse templates

Starting with straxion 0.5.0, `qualiphide_sr5_offline` uses the v2 SR5-DM
templates for pulse injection and hit classification. These 41 templates come
from 8,165 unsalted offline v1 runs across 137 correction sets. For each
channel, the calibration selected photon candidates with
`45 < 49.64 * best_aOF < 60` meV, aligned the pulses over ten iterations
using that channel’s noise spectrum, and normalized the median pulse to a
peak of 1.54 × 10⁻⁶ in dx, the nominal 25 µm photon response.

The shared injection code uses
`PHOTON_25um_meV` (49.62 meV) for a unit pulse. The SR5-DM template selection
and the default substrate-event conversion of `best_aOF` use 49.64 meV per
unit. Keep these conventions fixed when comparing v1 and v2. Equal peak
heights can yield different fitted amplitudes because the filter uses the
whole pulse window.

The regenerated files replace the previous templates in
`straxion/msc/sr5_dm_template_interps`. Reuse the frozen phase reference and
each acquisition’s original scan files for reprocessing. The new template
content hash changes strax keys from `records` onward. The online context
takes its template folder explicitly.
