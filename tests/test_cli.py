"""CLI smoke test: the build -> .qor -> render / wl / rotate spine runs end to end, the two-level
help wiring holds, and a non-artifact is rejected with a clean error instead of a traceback.

The numerical kernels have their own analytic tests; this guards the command wiring (argument
parsing, help levels, config assembly, volume save/load, PNG output) they never touch. It runs on
the tiny hand-written mesh from :mod:`test_readers`, with the cheapest grid, the nearest-cell
resampler (the k-NN default needs more cells than the mesh has), the ``fast`` quality preset, and
a 64x64 image, pinned to ``--device cpu`` so it is deterministic and GPU-free. It also checks that
no stage of a command that is pinned to the CPU asks for a GPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image
from test_readers import MINIMAL_CFMESH

from qorona.cli.main import main


def test_cli_build_render_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = tmp_path / "minimal.CFmesh"
    mesh.write_text(MINIMAL_CFMESH)
    volume = tmp_path / "mini.qor"
    image = tmp_path / "mini.png"
    runner = CliRunner()

    # Each command of this test that takes --device gets --device cpu. A device request that a call
    # drops on its way down becomes "auto", which can select a GPU. The test machine can have no
    # GPU, so the test records each request that reaches the GPU selection: there must be none.
    gpu_requests: list[tuple[str, str]] = []

    def record_gpu_request(requested: str, stage: str) -> str:
        gpu_requests.append((requested, stage))
        return "cpu"

    monkeypatch.setattr("qorona.accel._resolve_gpu", record_gpu_request)

    # The two-level help: the default view keeps the engine knobs out and points to --help-all;
    # the full view shows them under their pipeline-stage section. Hand-rolled formatter wiring
    # that click no longer guarantees, so it is guarded here with the rest of the CLI plumbing.
    curated = runner.invoke(main, ["run", "-h"])
    assert curated.exit_code == 0, curated.output
    assert "--rtol" not in curated.output
    assert "--help-all" in curated.output
    full = runner.invoke(main, ["run", "--help-all"])
    assert full.exit_code == 0, full.output
    assert "--rtol" in full.output
    assert "Volume:" in full.output

    build_options = [
        "--timestamp",
        "2024-01-01T00:00:00",
        "--frame",
        "stonyhurst",
        "--resampler",
        "nearest-cell",
        "--inner-radius",
        "1",
        "--outer-radius",
        "2.5",
        "--n-r",
        "6",
        "--n-theta",
        "6",
        "--n-phi",
        "12",
        "--quality",
        "fast",
        "--device",
        "cpu",
        "--quiet",
    ]
    build = runner.invoke(main, ["build", str(mesh), "-o", str(volume), *build_options])
    assert build.exit_code == 0, build.output
    assert volume.exists()

    # The other two builders and the one-shot chain reach the tracer by other routes.
    by_reference = runner.invoke(
        main,
        [
            "build",
            str(mesh),
            "-o",
            str(tmp_path / "ref.qor"),
            "--builder",
            "reference",
            *build_options,
        ],
    )
    assert by_reference.exit_code == 0, by_reference.output
    one_shot = runner.invoke(
        main,
        [
            "run",
            str(mesh),
            "-o",
            str(tmp_path / "one_shot.png"),
            "--builder",
            "per-voxel",
            "--fov",
            "2.5",
            "--width",
            "32",
            "--height",
            "32",
            *build_options,
        ],
    )
    assert one_shot.exit_code == 0, one_shot.output

    render = runner.invoke(
        main,
        [
            "render",
            str(volume),
            "-o",
            str(image),
            "--fov",
            "2.5",
            "--observer",
            "earth",
            "--width",
            "64",
            "--height",
            "64",
            "--device",
            "cpu",
            "--quiet",
        ],
    )
    assert render.exit_code == 0, render.output
    assert image.exists()

    # The composite mode (disk filled with its near-side structure) shares the wiring but takes
    # the opaque integration path and the layered finalize; guard it end to end too.
    composite_image = tmp_path / "mini_composite.png"
    composite = runner.invoke(
        main,
        [
            "render",
            str(volume),
            "-o",
            str(composite_image),
            "--fov",
            "2.5",
            "--occult",
            "composite",
            "--width",
            "64",
            "--height",
            "64",
            "--device",
            "cpu",
            "--quiet",
        ],
    )
    assert composite.exit_code == 0, composite.output
    assert composite_image.exists()

    # The white-light product off the same baked artifact: exercises the input auto-detect, the
    # stored density, and the default Newkirk vignette.
    wl_image = tmp_path / "mini_wl.png"
    wl = runner.invoke(
        main,
        [
            "wl",
            str(volume),
            "-o",
            str(wl_image),
            "--fov",
            "2.5",
            "--width",
            "48",
            "--height",
            "48",
            "--quiet",
        ],
    )
    assert wl.exit_code == 0, wl.output
    assert wl_image.exists()

    # The rotation movie (composite by default): frame k renders the start camera at the longitude
    # 30 - k*90 (mod 360), through the same render step as `render`. Frame 1 (300°) pins the step
    # and its sign, since 30 + 90 = 120 is frame 3; the two views differ on this volume, so a
    # reversed step fails.
    frames_dir = tmp_path / "frames"
    view = ["--fov", "2.5", "--width", "32", "--height", "32", "--no-annotate", "--device", "cpu"]
    movie = runner.invoke(
        main,
        [
            "rotate",
            "q",
            str(volume),
            "-o",
            str(tmp_path / "mini.gif"),
            "--frames",
            "4",
            "--longitude",
            "30",
            "--keep-frames",
            str(frames_dir),
            *view,
            "--quiet",
        ],
    )
    assert movie.exit_code == 0, movie.output
    kept = sorted(frames_dir.glob("mini_*.png"))
    assert len(kept) == 4
    with Image.open(tmp_path / "mini.gif") as gif:
        assert gif.n_frames >= 1  # Pillow merges identical consecutive frames
    single = tmp_path / "lon300.png"
    composite_at_300 = ["--longitude", "300", "--occult", "composite", *view, "--quiet"]
    reference = runner.invoke(main, ["render", str(volume), "-o", str(single), *composite_at_300])
    assert reference.exit_code == 0, reference.output
    frame_1, frame_3, at_300 = (np.asarray(Image.open(path)) for path in (*kept[1::2], single))
    assert np.array_equal(frame_1, at_300)
    assert not np.array_equal(frame_1, frame_3)

    # A non-artifact (the mesh fed where a .qor is expected) is rejected as a clean ClickException,
    # not a traceback: SystemExit from click, with the loader's message reaching the user.
    rejected = runner.invoke(
        main,
        [
            "render",
            str(mesh),
            "-o",
            str(image),
            "--fov",
            "2.5",
            "--longitude",
            "0",
            "--device",
            "cpu",
            "--quiet",
        ],
    )
    assert rejected.exit_code != 0
    assert isinstance(rejected.exception, SystemExit)
    assert "not a" in rejected.output.lower()

    assert gpu_requests == []
