"""Tests for ``ai_link_estimation.onnx_export``.

The export path converts every ``*.joblib`` estimator in a model directory to an
ONNX file named after the model's stem. These tests cover:

* the clear ``RuntimeError`` raised when the optional ``skl2onnx`` dependency is
  missing (always runs, no optional packages needed);
* output-directory creation and the empty-directory case;
* sorted, stem-named output files for a regressor and a classifier of the same
  kinds the training pipeline writes (``RandomForestRegressor`` and
  ``RandomForestClassifier`` over the 12 constellation-statistic features);
* numerical parity between scikit-learn and ONNX Runtime on the exported files;
* the ``main()`` command-line entry point.

Tests that need ``skl2onnx``, ``onnx`` or ``onnxruntime`` are skipped with
``pytest.importorskip`` when the optional ``edge`` extra is not installed. Models
are tiny and seeded, so the module runs on CPU in well under a few seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from ai_link_estimation import onnx_export
from ai_link_estimation.features import FEATURE_COLUMNS
from ai_link_estimation.onnx_export import export_models

N_FEATURES = len(FEATURE_COLUMNS)


def _training_data(n_samples: int = 64, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_samples, N_FEATURES)).astype(np.float32)
    y_reg = x[:, 0] * 2.0 - x[:, 1] + 0.1 * rng.standard_normal(n_samples)
    y_cls = (x[:, 2] > 0).astype(int)
    return x, y_reg, y_cls


def _write_models(model_dir: Path) -> np.ndarray:
    """Fit and save one regressor and one classifier; return the feature matrix."""
    x, y_reg, y_cls = _training_data()
    model_dir.mkdir(parents=True, exist_ok=True)
    regressor = RandomForestRegressor(n_estimators=5, max_depth=4, random_state=11).fit(x, y_reg)
    classifier = RandomForestClassifier(n_estimators=5, max_depth=4, random_state=11).fit(x, y_cls)
    joblib.dump(regressor, model_dir / "snr_regressor.joblib")
    joblib.dump(classifier, model_dir / "channel_classifier.joblib")
    return x


def test_export_models_without_skl2onnx_raises_runtime_error(tmp_path, monkeypatch):
    # A None entry in sys.modules makes ``import skl2onnx`` raise ImportError.
    monkeypatch.setitem(sys.modules, "skl2onnx", None)
    monkeypatch.setitem(sys.modules, "skl2onnx.common.data_types", None)
    output_dir = tmp_path / "onnx"

    with pytest.raises(RuntimeError, match="requires skl2onnx") as excinfo:
        export_models(tmp_path, output_dir)

    assert isinstance(excinfo.value.__cause__, ImportError)
    assert not output_dir.exists(), "no output directory should be created before the import check"


def test_export_models_empty_dir_creates_output_and_returns_empty(tmp_path):
    pytest.importorskip("skl2onnx")
    output_dir = tmp_path / "nested" / "onnx"

    exported = export_models(tmp_path, output_dir)

    assert exported == []
    assert output_dir.is_dir()


def test_export_models_writes_sorted_stem_named_files(tmp_path):
    pytest.importorskip("skl2onnx")
    onnx = pytest.importorskip("onnx")
    model_dir = tmp_path / "models"
    _write_models(model_dir)
    (model_dir / "notes.txt").write_text("not a model\n")

    exported = export_models(model_dir, tmp_path / "onnx")

    assert [p.name for p in exported] == ["channel_classifier.onnx", "snr_regressor.onnx"]
    for path in exported:
        assert path.parent == tmp_path / "onnx"
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        (graph_input,) = model.graph.input
        assert graph_input.name == "input"
        dims = graph_input.type.tensor_type.shape.dim
        assert dims[1].dim_value == N_FEATURES


def test_exported_models_match_sklearn_predictions(tmp_path):
    pytest.importorskip("skl2onnx")
    ort = pytest.importorskip("onnxruntime")
    model_dir = tmp_path / "models"
    x = _write_models(model_dir)
    output_dir = tmp_path / "onnx"

    export_models(model_dir, output_dir)

    regressor = joblib.load(model_dir / "snr_regressor.joblib")
    reg_session = ort.InferenceSession(str(output_dir / "snr_regressor.onnx"),
                                       providers=["CPUExecutionProvider"])
    reg_onnx = reg_session.run(None, {"input": x})[0].ravel()
    np.testing.assert_allclose(reg_onnx, regressor.predict(x), rtol=1e-4, atol=1e-4)

    classifier = joblib.load(model_dir / "channel_classifier.joblib")
    cls_session = ort.InferenceSession(str(output_dir / "channel_classifier.onnx"),
                                       providers=["CPUExecutionProvider"])
    cls_labels = cls_session.run(None, {"input": x})[0]
    np.testing.assert_array_equal(cls_labels, classifier.predict(x))


def test_main_exports_and_prints_paths(tmp_path, monkeypatch, capsys):
    pytest.importorskip("skl2onnx")
    model_dir = tmp_path / "models"
    _write_models(model_dir)
    output_dir = tmp_path / "onnx"
    monkeypatch.setattr(sys, "argv", ["onnx_export", "--model-dir", str(model_dir),
                                      "--output-dir", str(output_dir)])

    onnx_export.main()

    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        f"Exported {output_dir / 'channel_classifier.onnx'}",
        f"Exported {output_dir / 'snr_regressor.onnx'}",
    ]
