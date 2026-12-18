"""Acceptance boundaries for the nominal-background photon selection."""

import numpy as np
import pytest
import strax
import straxion
from straxion.plugins.hit_classification import DxHitClassification, photon_amplitude_consistent
from straxion.plugins.hits import DxHits


def classifier(**config):
    plugin = DxHitClassification()
    plugin.config = {name: option.default for name, option in plugin.takes_config.items()}
    plugin.config.update(config)
    plugin.max_spike_coincidence = plugin.config["max_spike_coincidence"]
    return plugin


def rows(n=1):
    data = np.zeros(n, dtype=DxHitClassification().infer_dtype())
    data["kappa"] = 38  # 1 ms at the default fs
    data["best_chi2"] = 1
    data["n_spikes_coinciding"] = 1
    data["hit_coincidence"] = 1
    data["legacy_spike_coincidence_valid"] = True
    data["peak_ma_valid"] = True
    return data


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("n_spikes_coinciding", 0, True),
        ("n_spikes_coinciding", 3, True),
        ("n_spikes_coinciding", 4, False),
        ("n_spikes_coinciding", 5, False),
        ("kappa", 0.4 * 38, False),
        ("kappa", 0.5 * 38, False),
        ("kappa", 0.501 * 38, True),
        ("kappa", 2.499 * 38, True),
        ("kappa", 2.5 * 38, False),
        ("kappa", np.nan, False),
        ("kappa", np.inf, False),
        ("best_chi2", 0.8, False),
        ("best_chi2", 0.801, True),
        ("best_chi2", np.nan, False),
        ("is_symmetric_spike", True, False),
        ("is_truncated_hit", True, False),
    ],
)
def test_nominal_background_decision_boundaries(field, value, expected):
    data = rows()
    data[field] = value
    classifier().compute_photon_selection(data, data)
    assert bool(data["is_photon_candidate"][0]) is expected


def test_amplitude_boundaries():
    # Low energy tests the absolute excess. High energy tests the ratio.
    ma = np.array([35, 35.01, 50, 50.01, 80, 80.01, 30, 70, np.nan, 30])
    of = np.array([10, 10, 25, 25, 40, 40, 10, 40, 20, np.inf])
    valid = photon_amplitude_consistent(ma / (49.64 / 1.54e-6), of / 49.64)
    np.testing.assert_array_equal(
        valid, [True, False, True, False, True, False, True, True, False, False]
    )


@pytest.mark.parametrize("mode", ["legacy_record", "hit_peaks"])
def test_default_amplitude_cut_and_legacy_override(mode):
    data = rows(5)
    data["channel"] = [13, 0, 13, 23, 40]
    data["amplitude_moving_average"] = np.array([60, 60, 30, 70, 20]) * 1.54e-6 / 49.64
    data["best_aOF"] = np.array([15, 15, 10, 40, 15]) / 49.64
    data["is_truncated_hit"][-1] = True
    legacy = classifier(classification_coincidence_mode=mode, photon_amplitude_consistency=False)
    legacy.compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_photon_candidate"], [True, True, True, True, False])
    plugin = classifier(classification_coincidence_mode=mode)
    plugin.compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_photon_candidate"], [False, False, True, True, False])
    plugin.compute_photon_selection(data[:0], data[:0])


@pytest.mark.parametrize("chi2,delay", [(True, True), (True, False), (False, True), (False, False)])
def test_sr5_independent_quality_cuts(chi2, delay):
    plugin = classifier(photon_energy_chi2=chi2, photon_peak_delay=delay)
    plugin.dt_exact = 26214.4
    dt = plugin.dt_exact / 1e9
    plugin.t_max_dict = {13: 212.1 * dt}
    plugin.t_max = 210 * dt
    data = rows(10)
    data["best_aOF"] = np.array([6, 15, 20, 35, 35, 65, 69, 71, 71, 20]) / 49.64
    data["best_chi2"] = [1, 1, 1, 1.58, 1.59, 2.0, 2.14, 6, 0.7, 1]
    data["channel"] = [0, 13, 13, 2, 3, 4, 5, 6, 7, 8]
    data["best_OF_shift"] = [-3, 6, -7, 0, 1, 2, 3, 0, 0, 0]
    hit_plugin = DxHits()
    hit_plugin.config = {"fs": plugin.config["fs"]}
    hits = np.zeros(10, dtype=hit_plugin.infer_dtype())
    hits["legacy_spike_coincidence_valid"] = True
    ma = hits["data_dx_moving_average"]
    center = np.where(data["channel"] == 13, 212, 210) + data["best_OF_shift"]
    ma[np.arange(10), center + [40, 39, -10, -9, 0, 100, 0, 90, 90, 0]] = 1
    ma[3, center[3] + 60] = 0.5
    ma[9, center[9] + 101] = 2  # The global maximum is outside the local window.
    plugin.compute_photon_selection(data, hits)
    np.testing.assert_array_equal(
        data["is_photon_candidate"],
        [not delay, True, not delay, True, not chi2, not delay, not chi2, True, False, True],
    )
    plugin.compute_photon_selection(data[:0], hits[:0])


def test_sr5_exact_energy_and_chi2_boundaries():
    # Use float64 estimates so exact physical endpoints survive storage.
    original = rows()
    fields = [
        (n, float if n in ("best_aOF", "best_chi2") else original.dtype[n])
        for n in original.dtype.names
    ]
    data = np.zeros(2, dtype=fields)
    for name in data.dtype.names:
        data[name] = original[name]
    data["best_aOF"] = np.array([35, 70]) / 49.64
    data["best_chi2"] = [1.5875, 3]
    plugin = classifier(photon_energy_chi2=True, photon_peak_delay=True)
    # No surviving low-energy rows means no waveform access.
    plugin.compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_photon_candidate"], [False, True])


def test_previous_spike_cut_can_be_restored():
    data = rows(3)
    data["n_spikes_coinciding"] = [3, 4, 5]
    classifier().compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_coincident_with_spikes"], [False, True, True])
    classifier(max_spike_coincidence=4).compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_coincident_with_spikes"], [False, False, True])
    np.testing.assert_array_equal(data["is_photon_candidate"], [True, True, False])


def test_previous_kappa_minimum_can_be_restored():
    data = rows(2)
    data["kappa"] = [0.6 * 38, 38]
    classifier().compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_photon_candidate"], [True, True])
    classifier(photon_kappa_min_ms=0.7).compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_photon_candidate"], [False, True])


def test_kappa_units_use_configured_sampling_frequency():
    data = rows()
    data["kappa"] = 19  # 1 ms at 19 kHz, 0.5 ms at 38 kHz
    classifier(fs=19000).compute_photon_selection(data, data)
    assert data["is_photon_candidate"][0]
    classifier().compute_photon_selection(data, data)
    assert not data["is_photon_candidate"][0]


def test_missing_legacy_count_fails_instead_of_passing_negative_sentinel():
    for field, value in [("legacy_spike_coincidence_valid", False), ("n_spikes_coinciding", -1)]:
        data = rows()
        data[field] = value
        with pytest.raises(ValueError, match="compute_legacy_spike_coincidence"):
            classifier().compute_photon_selection(data, data)


def test_explicit_peak_mode_keeps_shape_cuts_and_rejects_unknown_timing():
    data = rows(5)
    data["legacy_spike_coincidence_valid"] = False
    data["n_spikes_coinciding"] = -1
    data["hit_coincidence"][1] = 2
    data["peak_ma_valid"][2] = False
    data["kappa"][3] = 0.4 * 38
    data["best_chi2"][4] = 0.7
    classifier(classification_coincidence_mode="hit_peaks").compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_photon_candidate"], [True, False, False, False, False])


def test_configured_cuts_and_empty_input():
    plugin = classifier(
        max_spike_coincidence=2,
        photon_kappa_min_ms=0.9,
        photon_kappa_max_ms=1.1,
        photon_min_best_chi2=1.5,
    )
    data = rows(4)
    data["best_chi2"] = 2
    data["n_spikes_coinciding"][1] = 3
    data["kappa"][2] = 1.2 * 38
    data["best_chi2"][3] = 1.4
    plugin.compute_photon_selection(data, data)
    np.testing.assert_array_equal(data["is_photon_candidate"], [True, False, False, False])
    plugin.compute_photon_selection(data[:0], data[:0])


@pytest.mark.parametrize(
    "config",
    [{"photon_kappa_min_ms": 2.5}, {"photon_kappa_max_ms": np.nan}, {"photon_min_best_chi2": -1}],
)
def test_invalid_selection_configuration(config):
    with pytest.raises(ValueError):
        classifier(**config).setup()


@pytest.mark.parametrize(
    "config",
    [
        {"photon_kappa_min_ms": 0.7},
        {"photon_kappa_max_ms": 2.4},
        {"photon_min_best_chi2": 0.9},
        {"photon_amplitude_consistency": False},
        {"max_spike_coincidence": 4},
        {"classification_coincidence_mode": "hit_peaks"},
        {"compute_legacy_spike_coincidence": False},
    ],
)
def test_selection_changes_invalidate_strax_lineage(config):
    base = straxion.qualiphide_thz_offline(calibration_mode="per_scan")
    context = strax.Context(config=base.config, register=list(base._plugin_class_registry.values()))
    original = context.key_for("run_A", "hit_classification").lineage_hash
    context.set_config(config)
    assert context.key_for("run_A", "hit_classification").lineage_hash != original


def test_default_context_produces_required_legacy_counts():
    assert DxHits.takes_config["compute_legacy_spike_coincidence"].default is True
    assert classifier().config["classification_coincidence_mode"] == "legacy_record"
