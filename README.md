# straxion
[![Test package](https://github.com/WashU-Astroparticle-Lab/straxion/actions/workflows/pytest.yml/badge.svg?branch=main)](https://github.com/WashU-Astroparticle-Lab/straxion/actions/workflows/pytest.yml)
[![Coverage Status](https://coveralls.io/repos/github/WashU-Astroparticle-Lab/straxion/badge.svg?branch=main)](https://coveralls.io/github/WashU-Astroparticle-Lab/straxion?branch=main)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![CodeFactor](https://www.codefactor.io/repository/github/washu-astroparticle-lab/straxion/badge)](https://www.codefactor.io/repository/github/washu-astroparticle-lab/straxion)
[![DOI](https://zenodo.org/badge/1016286970.svg)](https://doi.org/10.5281/zenodo.19411231)

[`strax`](https://github.com/AxFoundation/strax)-based time series analysis for single photon counting experiments. `straxion` is currently used by (new) [*QAULIPHIDE*](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.130.231001) dark photon search experiments.

## Installation

Ideally, `straxion` works with Python 3.11 or 3.12. Python 3.13 is not recommended due to lack of support from `strax` (by `strax 2.1.1`).

```
cd straxion
pip install -e ./
```

## Tutorials
- For individual SR5 Zarr acquisitions, use the [SR5 single-run wrapper](docs/sr5_online.md)
  with explicit scan filenames and SR3 templates.
- For completed SR5-DM acquisitions, use the [SR5 offline context](docs/sr5_offline.md)
  with an operating-phase reference and the bundled SR5-DM templates.
- For completed SR1–4 science runs, use the [offline production workflow](docs/OFFLINE_PRODUCTION.md).
  The offline context defaults to frozen epoch-averaged maps; per-scan processing requires
  `calibration_mode="per_scan"`.
- See [this document](https://strax.readthedocs.io/en/latest/) for `strax` related functionality.
- Check `notebooks/` for `straxion` tutorials in the *QUALIPHIDE* context.

## Tests
The test pipeline in `tests/` is built based on synthesized data contained in the released tag `test-data`. Please refer to `docs/SECURE_TEST_DATA_SETUP.md` for how to update or add test data. The tests are triggered every time a commit is made in a pull request, and one can refer to `Actions` of this repo for examples.

## Contribution
- **This is a public repo. Please avoid putting sensitive information about the experiments in either plots or code.**
- Please make a pull request for any development, except for documentation-related edits.
- Note that [`pre-commit`](https://pre-commit.com) will automatically examine and try to fix the code styles for each commit. Sometimes the fix cannot be done automatically, and you will need to update manually at your discretion.
- Please avoid bumping versions of this package or the plugins without communication with other developers.

### Photon-candidate selection

The default `is_photon_candidate` flag matches the nominal-background analysis:
clean waveform flags, fewer than five record-threshold coincident spikes,
0.7 < kappa < 2.5 ms, and `best_chi2 > 0.8`. Kappa is converted from samples
using the configured sampling frequency. See [the selection contract](docs/PEAK_CONTRACT.md#groups-events-and-comparison-modes)
for tracked cut options, the explicit peak-coincidence alternative, and cache migration.
