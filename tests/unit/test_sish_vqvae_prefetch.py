"""Exercise ordered crop prefetching without a GPU or external slide data."""

from contextlib import closing
from threading import Event, current_thread
from threading import enumerate as threads
from time import perf_counter
from tracemalloc import get_traced_memory, start, stop

import numpy as np
import pytest
import torch
from pathforge.slide_retrieval.search_strategies.strategies.sish import (
    sish_vqvae_descriptors as descriptors,
)


@pytest.fixture
def model():
    """Return an identity encoder with a parameter identifying its CPU device."""
    encoder = torch.nn.Identity()
    encoder.register_parameter("anchor", torch.nn.Parameter(torch.zeros(1)))
    return encoder


def _batches(count=5, batch_size=2, depth=2):
    """Build batches from (N,2) coordinates with a fake open slide."""
    return descriptors._iter_sish_crop_batches(
        coords=np.column_stack((np.arange(count), np.zeros(count))),
        tiling_spec={"tile_px": 256, "tile_mpp": 0.5},
        slide_processor=object(),
        slide_wsi=object(),
        batch_size=batch_size,
        prefetch_batches=depth,
    )


@pytest.mark.parametrize("count", [0, 1, 5])
def test_prefetch_matches_serial_descriptors(monkeypatch, count, model):
    """Preserve exact inputs, row order and tail batches, including empty slides."""
    monkeypatch.setattr(
        descriptors,
        "read_canonical_sish_crop",
        lambda **kw: np.full((4, 4, 3), kw["x_level0"], dtype=np.uint8),
    )
    results = []
    for depth in (0, 1, 2):
        batches = list(_batches(count=count, depth=depth))
        rows = [
            row
            for batch in batches
            for row in descriptors._encode_latent_batch(batch, model)
        ]
        results.append(np.asarray(rows))
        assert [len(batch) for batch in batches] == (
            [2] * (count // 2) + ([1] if count % 2 else [])
        )
    for result in results[1:]:
        np.testing.assert_array_equal(result, results[0])
    if count:
        np.testing.assert_allclose(
            results[0][:, 0], 2 * np.arange(count) / 255 - 1, atol=1e-7
        )


def test_prefetch_overlaps_consumption_and_bounds_read_ahead(monkeypatch):
    """A reader prepares the next batch while the main thread consumes one."""
    ahead = Event()
    calls = []

    def crop(**kwargs):
        calls.append((kwargs["x_level0"], current_thread().name))
        if len(calls) == 3:
            ahead.set()
        return np.zeros((2, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(descriptors, "read_canonical_sish_crop", crop)
    with closing(_batches(count=20, batch_size=1, depth=2)) as batches:
        next(batches)
        assert ahead.wait(timeout=5), "Reader did not overlap batch consumption"
    assert len(calls) == 3  # Consumed batch plus at most two prepared batches.
    assert all(name.startswith("vae-crops") for _, name in calls)
    assert not any(thread.name.startswith("vae-crops") for thread in threads())


@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("failure", ["decode", "shape"])
def test_crop_failures_propagate_and_join_reader(monkeypatch, depth, failure):
    """Decode/shape errors reach the caller and leave no background reader."""

    def crop(**kwargs):
        if failure == "decode":
            raise RuntimeError("decode failed")
        return np.zeros((2, 2), dtype=np.uint8)

    monkeypatch.setattr(descriptors, "read_canonical_sish_crop", crop)
    with (
        pytest.raises((RuntimeError, ValueError)),
        closing(_batches(depth=depth)) as batches,
    ):
        list(batches)
    assert not any(thread.name.startswith("vae-crops") for thread in threads())


@pytest.mark.parametrize("batch_size,depth", [(0, 2), (2, -1)])
def test_invalid_prefetch_settings(batch_size, depth):
    """Reject settings that cannot produce bounded positive batches."""
    with pytest.raises(ValueError, match="batch_size"):
        list(_batches(batch_size=batch_size, depth=depth))


def test_prefetch_pipeline_smoke_reports_time_and_memory(monkeypatch, model):
    """Smoke the crop-to-latent pipeline; record time and Python allocation peak."""
    monkeypatch.setattr(
        descriptors,
        "read_canonical_sish_crop",
        lambda **kw: np.full((32, 32, 3), kw["x_level0"], dtype=np.uint8),
    )
    start()
    started = perf_counter()
    try:
        with closing(_batches(count=9)) as batches:
            rows = [
                row
                for batch in batches
                for row in descriptors._encode_latent_batch(batch, model)
            ]
        _, peak = get_traced_memory()
        elapsed = perf_counter() - started
    finally:
        stop()
    assert np.asarray(rows).shape == (9, 3 * 32 * 32)
    print(
        f"synthetic prefetch smoke: elapsed_s={elapsed:.4f}, python_peak_bytes={peak}"
    )


def test_yaml_runtime_settings_survive_config_validation(minimal_fe_config, tmp_path):
    """Ensure the trial controls reach inference after YAML/Pydantic loading."""
    import yaml
    from pathforge.config.config import Config

    minimal_fe_config["experiment"]["sish"] = {
        "vqvae_batch_size": 8,
        "vqvae_prefetch_batches": 2,
    }
    path = tmp_path / "trial.yaml"
    path.write_text(yaml.safe_dump(minimal_fe_config))
    config = Config.from_yaml(path)
    assert config.experiment.sish.vqvae_batch_size == 8
    assert config.experiment.sish.vqvae_prefetch_batches == 2
    del minimal_fe_config["experiment"]["sish"]
    assert Config(**minimal_fe_config).experiment.sish is None


@pytest.mark.parametrize(
    "settings",
    [
        {"vqvae_batch_size": 0},
        {"vqvae_prefetch_batches": -1},
    ],
)
def test_runtime_config_rejects_invalid_limits(settings):
    """Reject impossible batch/queue limits before a worker claims slides."""
    from pathforge.config.config import SISHVQVAERuntimeConfig
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SISHVQVAERuntimeConfig(**settings)
