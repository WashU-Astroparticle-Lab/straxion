"""SR5-DM reference and actual-tone regression tests."""

from pathlib import Path
import shutil

import numpy as np
import pytest

import straxion
from straxion.constants import SR5_DM_TEMPLATE_FOLDER, SR5_DM_V1_TEMPLATE_FOLDER
from straxion.processing_provenance import SR5_DM_TEMPLATE_SHA256, SR5_DM_V1_TEMPLATE_SHA256
from straxion.processor.sr5 import SR5DxRecords
from tests.test_offline_calibration import write_scan
from tests.test_sr5 import make_acquisition


@pytest.fixture
def production(tmp_path):
    online, group, _ = make_acquisition(tmp_path)
    for stamp, scale in [(90, 1.0), (95, 1.24)]:
        files = straxion.sr5_dm_scan_files(tmp_path, stamp)
        Path(files["fres"]).parent.mkdir()
        write_scan(tmp_path, stamp, scale)
        for role, filename in files.items():
            old = online.config["sr5_scan_files"][role].replace("-90.npy", f"-{stamp}.npy")
            shutil.copyfile(old, filename)
    # A non-DM set in the middle of the run must not contribute.
    alien = tmp_path / "SR5_set-92"
    alien.mkdir()
    np.save(alien / "fres_a0p5-92.npy", [9e9])
    ref = straxion.prepare_sr5_dm_reference(tmp_path, tmp_path / "reference.npz", n_channels=1)
    offline = straxion.qualiphide_sr5_offline(
        group_path=group,
        scan_files=straxion.sr5_dm_scan_files(tmp_path, 90),
        reference_path=ref,
        output_folder=tmp_path / "offline",
        config={"channel_map": online.config["channel_map"]},
    )
    return online, offline, ref


def test_joint_curve_and_actual_operating_phase(production):
    online, offline, ref = production
    p = offline.get_single_plugin("100", "records")
    np.testing.assert_equal(p.config["sr5_fres"], (1e9 + 25,))
    # The actual tone is between fine scan bins; compute its phase independently.
    order = np.argsort(p.fine_f[0])
    phases = np.unwrap(np.real(p.fine_z_corrected[0, order]))
    phase = np.interp(1e9 + 25, p.fine_f[0, order], phases) % (2 * np.pi)
    assert p.thetas_at_fres[0] == pytest.approx(phase)
    assert abs(phase - p.fine_z_corrected[0, np.argmin(abs(p.fine_f[0] - 1e9))].real) > 1e-6
    with np.load(ref) as data:
        assert data["set_timestamps"].tolist() == [90, 95]
        theta, y = data["theta"][0], data["fractional_frequency"][0]
        # Reconstruct the reference independently from each scan's corrected angle and frequency.
        normalized = []
        anchor = data["anchor_phase"][0]
        for stamp in (90, 95):
            scan = SR5DxRecords()
            scan.config = dict(
                p.config,
                sr5_scan_files=straxion.sr5_dm_scan_files(ref.parent, stamp),
                sr5_fres=(1e9,),
            )
            scan._setup_iq_correction_and_calibration()
            angle = scan.fine_z_corrected[0].real
            order = np.argsort(angle)
            frequency = scan.fine_f[0, order]
            fref = np.interp(anchor, angle[order], frequency)
            normalized.append(np.interp(theta, angle[order], (frequency - fref) / fref))
        np.testing.assert_allclose(y, np.median(normalized, axis=0), atol=1e-14)
        for delta in (0.0, -0.2, -0.7, 0.15):
            expected = (np.interp(phase + delta, theta, y) - np.interp(phase, theta, y)) / (
                1 + np.interp(phase, theta, y)
            )
            mapped = (
                np.interp(delta, p.interp_x_data[0], p.interp_y_data[0]) / p.interpolated_freqs[0]
                - 1
            )
            assert mapped == pytest.approx(expected, abs=4e-16)
    for target in ("records", "hit_classification"):
        setup = offline.get_single_plugin("100", target)
        assert setup.config["template_interp_folder"] == SR5_DM_TEMPLATE_FOLDER
        assert setup.config["template_content_sha256"] == SR5_DM_TEMPLATE_SHA256
        assert str(offline.key_for("100", target)) != str(online.key_for("100", target))
    records = offline.get_array("100", "records", progress_bar=False)
    assert records["channel"].tolist() == [0]
    assert np.isfinite(records["data_dx"]).all()
    # The records pipeline subtracts a constant baseline after calibrating each waveform.
    theta_data = records["data_dtheta"][0] + phase
    assert theta.min() < theta_data.min() <= theta_data.max() < theta.max()
    delta_dx = (np.interp(theta_data, theta, y) - np.interp(phase, theta, y)) / (
        1 + np.interp(phase, theta, y)
    )
    np.testing.assert_allclose(np.diff(records["data_dx"][0]), np.diff(delta_dx), atol=2e-9)
    offline.make("100", "hit_classification", progress_bar=False)
    assert offline.is_stored("100", "hit_classification")
    assert records["dx_extrapolated"][0] == np.any(
        (records["data_dtheta"][0] < p.interp_x_data[0][0])
        | (records["data_dtheta"][0] > p.interp_x_data[0][-1])
    )
    assert str(online.key_for("100", "raw_records")) == str(offline.key_for("100", "raw_records"))


def test_reference_and_scan_provenance(production):
    _, offline, ref = production
    key = str(offline.key_for("100", "records"))
    assert key == str(offline.new_context().key_for("100", "records"))
    with pytest.raises(FileExistsError):
        straxion.prepare_sr5_dm_reference(ref.parent, ref, n_channels=1)
    scan = offline.config["sr5_scan_files"]["wide_z"]
    np.save(scan, np.load(scan) * 0.97)
    with pytest.raises(ValueError, match="absent"):
        offline.get_single_plugin("100", "records")
    with ref.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="reference changed"):
        offline.key_for("100", "hits")


def test_offline_ignores_trailing_tones(production, tmp_path):
    _, offline, _ = production
    # Reuse the same one-channel scan for a group with extra acquired tones.
    _, group, counts = make_acquisition(tmp_path / "extra", n_channels=3, scan_channels=1)
    ctx = offline.new_context(config={"sr5_group_path": str(group)})
    records = ctx.get_single_plugin("100", "records")
    assert len(records.i_model_vals) == len(records.interp_x_data) == 1
    assert counts.shape[1] == 3
    assert ctx.get_array("100", "records", progress_bar=False)["channel"].tolist() == [0]


@pytest.fixture
def template_contexts(production, tmp_path):
    _, v2, reference = production
    v1 = straxion.qualiphide_sr5_offline(
        group_path=v2.config["sr5_group_path"],
        scan_files=v2.config["sr5_scan_files"],
        reference_path=reference,
        output_folder=tmp_path / "offline",
        template_interp_folder=SR5_DM_V1_TEMPLATE_FOLDER,
        config={"channel_map": v2.config["channel_map"]},
    )
    return v1, v2


def test_sr5_template_versions(template_contexts):
    v1, v2 = template_contexts
    for ctx, digest in ((v1, SR5_DM_V1_TEMPLATE_SHA256), (v2, SR5_DM_TEMPLATE_SHA256)):
        for target in ("records", "hit_classification"):
            plugin = ctx.get_single_plugin("100", target)
            assert plugin.config["template_content_sha256"] == digest
            folder = Path(plugin.config["template_interp_folder"])
            assert {p.name for p in folder.glob("*.pkl")} == {
                f"ch{ch}_template_interp.pkl" for ch in range(41)
            }
    assert str(v1.key_for("100", "raw_records")) == str(v2.key_for("100", "raw_records"))
    for target in ("records", "hits", "noises", "hit_classification", "substrate_events"):
        assert str(v1.key_for("100", target)) != str(v2.key_for("100", target))


@pytest.mark.parametrize("index", [0, 1], ids=["v1", "v2"])
def test_sr5_unit_template_peak(template_contexts, index):
    ctx = template_contexts[index]
    records = ctx.get_single_plugin("100", "records")
    fit = ctx.get_single_plugin("100", "hit_classification")
    waveform = np.zeros(straxion.HIT_WINDOW_LENGTH_LEFT + straxion.HIT_WINDOW_LENGTH_RIGHT)
    for ch in range(41):
        interp = fit.At_interp_dict[ch]
        t_max = fit.t_max_dict[ch]
        window = fit.modify_template(
            waveform,
            fit.dt_exact / straxion.SECOND_TO_NANOSECOND,
            0,
            At_interp=interp,
            t_max_seconds=t_max,
            apply_window=True,
            of_window_left=fit.of_window_left,
            of_window_right=fit.of_window_right,
        )
        peaks = (
            interp.y.max(),
            interp(t_max),
            window.max(),
            records.interpolated_template_dict[ch].max(),
        )
        np.testing.assert_allclose(peaks, 1.54e-6, rtol=1e-12, atol=0, err_msg=f"channel {ch}")
