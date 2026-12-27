import numpy as np
import pytest
import torch
from plyfile import PlyData

from depth_anything_3.specs import Gaussians, Prediction
from depth_anything_3.utils.export import gs


def make_prediction():
    # Leave one pixel of border for the exporter's 1/32 trim.
    n = 32 * 32
    return Prediction(
        depth=np.ones((1, 32, 32), dtype=np.float32),
        is_metric=1,
        scale_factor=0.25,
        extrinsics=np.eye(4, dtype=np.float32)[None],
        intrinsics=np.eye(3, dtype=np.float32)[None],
        gaussians=Gaussians(
            means=torch.tensor([1.0, -2.0, 4.0]).repeat(1, n, 1),
            scales=torch.tensor([0.1, 0.2, 0.3]).repeat(1, n, 1),
            rotations=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, n, 1),
            harmonics=torch.zeros(1, n, 3, 1),
            opacities=torch.full((1, n), 0.5),
        ),
    )


@pytest.mark.parametrize(
    "metric, supplied_poses, factor",
    [(True, False, 0.25), (False, False, 1.0), (True, True, 1.0)],
)
def test_gaussian_ply_scale(tmp_path, metric, supplied_poses, factor):
    prediction = make_prediction()
    prediction.is_metric = metric
    prediction.gaussians.has_input_extrinsics = supplied_poses
    means = prediction.gaussians.means.clone()
    scales = prediction.gaussians.scales.clone()

    gs.export_to_gs_ply(prediction, str(tmp_path))
    vertices = PlyData.read(str(tmp_path / "gs_ply" / "0000.ply"))["vertex"]
    assert len(vertices.data) == 30 * 30
    for axis, name in enumerate("xyz"):
        np.testing.assert_allclose(vertices[name], means[0, 0, axis].item() * factor)
        np.testing.assert_allclose(
            np.exp(vertices[f"scale_{axis}"]), scales[0, 0, axis].item() * factor, rtol=1e-6
        )
    torch.testing.assert_close(prediction.gaussians.means, means)
    torch.testing.assert_close(prediction.gaussians.scales, scales)


def test_video_preserves_metric_cameras(monkeypatch, tmp_path):
    prediction = make_prediction()
    prediction.extrinsics[0, 0, 3] = 0.5
    original = prediction.extrinsics.copy()

    class StopBeforeRendering(Exception):
        pass

    def check_inputs(gaussians, extrinsics, **kwargs):
        assert gaussians is prediction.gaussians
        assert extrinsics[0, 0, 0, 3].item() == 2.0
        raise StopBeforeRendering

    monkeypatch.setattr(gs, "run_renderer_in_chunk_w_trj_mode", check_inputs)
    with pytest.raises(StopBeforeRendering):
        gs.export_to_gs_video(prediction, str(tmp_path))
    np.testing.assert_array_equal(prediction.extrinsics, original)
