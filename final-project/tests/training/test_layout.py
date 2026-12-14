"""The results layout is enforced where an output path is accepted, not merely defaulted.

`runs/` is one folder per experiment. A script default that points at the right folder does not
stop `--out runs/cv-x` from recreating the flat layout, so these tests pin the refusal on every
entry point that takes an output path, and pin that nothing legitimate is caught by it.
"""

from __future__ import annotations

import pytest

from totbb.training.layout import LayoutError, require_experiment_folder


@pytest.mark.parametrize(
    "bad",
    [
        "runs",
        "runs/",
        "runs/train",
        "runs/cv-baseline",
        "/home/someone/project/runs/cv-x",
        "../runs/gpu-seed-0",
    ],
)
def test_a_result_directory_directly_inside_runs_is_refused(bad):
    with pytest.raises(LayoutError, match="experiment"):
        require_experiment_folder(bad)


@pytest.mark.parametrize(
    "good",
    [
        "runs/trial-grid/cv-grid-unf4",
        "runs/single-split/gpu-seed-0",
        "runs/anything-new/cv-x",
        "/tmp/scratch/out",
        "scratch/layout-test/cv-aug-default",
        "out",
    ],
)
def test_a_result_directory_inside_an_experiment_folder_is_accepted(good):
    assert str(require_experiment_folder(good)) == good.rstrip("/")


def test_the_message_names_both_shapes_to_use_instead():
    with pytest.raises(LayoutError) as caught:
        require_experiment_folder("runs/cv-x")

    assert "runs/<experiment>/cv-<name>" in str(caught.value)
    assert "runs/single-split/<name>" in str(caught.value)


def test_the_error_is_a_value_error_so_callers_that_catch_those_still_work():
    assert issubclass(LayoutError, ValueError)


def test_cross_validate_refuses_before_doing_any_work(tmp_path):
    from totbb.training.crossval import cross_validate

    out = tmp_path / "runs" / "cv-x"
    with pytest.raises(LayoutError):
        cross_validate([], lambda *a, **k: {}, out_dir=out)

    assert not out.exists(), "a refused run must not leave a directory behind"


def test_fine_tune_refuses_before_doing_any_work(tmp_path):
    pytest.importorskip("torch", reason="needs the train dependency group")
    from totbb.training.train import fine_tune

    out = tmp_path / "runs" / "x"
    with pytest.raises(LayoutError):
        fine_tune([], [], [], out)

    assert not out.exists()


def test_the_cross_validation_command_refuses_before_reading_the_manifest(tmp_path, capsys):
    from totbb.training.crossval import main

    with pytest.raises(SystemExit) as caught:
        main(["--manifest", str(tmp_path / "does-not-exist.csv"), "--out", str(tmp_path / "runs" / "cv-x")])

    assert caught.value.code == 2
    assert "experiment" in capsys.readouterr().err


def test_the_single_run_command_refuses_a_flat_output(tmp_path, capsys):
    pytest.importorskip("torch", reason="needs the train dependency group")
    from totbb.training.train import main

    with pytest.raises(SystemExit) as caught:
        main(["--smoke", "--out", str(tmp_path / "runs" / "train")])

    assert caught.value.code == 2
    assert "experiment" in capsys.readouterr().err


def test_the_default_single_run_output_obeys_the_rule():
    """The default must pass its own guard, or the command could never run without --out."""
    pytest.importorskip("torch", reason="needs the train dependency group")
    import inspect

    from totbb.training import train

    source = inspect.getsource(train.main)
    assert '"runs/single-split/train"' in source
    require_experiment_folder("runs/single-split/train")
