from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from pathforge.core.datasets.wsi_dataset import WSI
from pathforge.core.io.slide_artifacts import tiles as tiles_io
from pathforge.core.io.slide_artifacts.atomic import atomic_slide_artifact_write
from pathforge.core.io.slide_artifacts.base import FileHandleH5
from pathforge.core.io.slide_retrieval import descriptors as descriptors_io
from pathforge.slide_retrieval.annotations import resolve_sample_annotations
from pathforge.slide_retrieval.representation_strategies.mean_rgb import (
    _build_slide_processor,
    _resolve_sample_slide_paths,
    _slide_retrieval_artifact_path,
)
from pathforge.slide_retrieval.search_strategies.strategies.sish.sish_assets import (
    configured_sish_asset_path,
    load_sish_vqvae_encoder,
)
from pathforge.slide_retrieval.search_strategies.strategies.sish.sish_crops import (
    read_canonical_sish_crop,
    sish_descriptor_contract,
)

logger = logging.getLogger(__name__)

SISH_VQVAE_DESCRIPTOR_NAME = "sish_vqvae_latent"


def resolve_sample_patch_sish_vqvae_latent(
    *,
    sample: Any,
    bag_id: str,
    config: Any,
    descriptor_name: str = SISH_VQVAE_DESCRIPTOR_NAME,
) -> np.ndarray:
    """Return the SISH VQ-VAE latent descriptors for one sample's patches."""
    if sample is None:
        raise ValueError("sample is required to resolve SISH VQ-VAE descriptors.")
    if config is None:
        raise ValueError("config is required to resolve SISH VQ-VAE descriptors.")

    artifact_paths = [
        Path(path) for path in list(getattr(sample, "artifact_paths", []) or [])
    ]
    slide_ids = [
        str(slide_id) for slide_id in list(getattr(sample, "slide_ids", []) or [])
    ]

    if not artifact_paths:
        raise ValueError(
            "sample.artifact_paths is required to resolve SISH VQ-VAE descriptors."
        )
    if len(slide_ids) != len(artifact_paths):
        raise ValueError(
            "sample.slide_ids and sample.artifact_paths must have the same length. "
            f"Got {len(slide_ids)} and {len(artifact_paths)}."
        )

    annotation_rows = None
    model = None
    slide_processor = None
    slide_paths_by_id: dict[str, Path | None] | None = None
    descriptor_parts: list[np.ndarray] = []
    for slide_id, artifact_path in zip(slide_ids, artifact_paths, strict=False):
        retrieval_artifact_path = _slide_retrieval_artifact_path(
            slide_artifact_path=artifact_path,
            slide_id=slide_id,
        )
        with FileHandleH5(artifact_path, mode="r") as slide_artifact:
            expected_rows = int(tiles_io.coords_num_rows(slide_artifact, bag_id=bag_id))

        if retrieval_artifact_path.is_file():
            with FileHandleH5(retrieval_artifact_path, mode="r") as retrieval_artifact:
                if descriptors_io.descriptor_exists(
                    retrieval_artifact,
                    tile_id=bag_id,
                    descriptor_name=descriptor_name,
                    expected_rows=expected_rows,
                    expected_metadata=_descriptor_contract(config),
                ):
                    descriptor_parts.append(
                        descriptors_io.read_descriptor(
                            retrieval_artifact,
                            tile_id=bag_id,
                            descriptor_name=descriptor_name,
                        )
                    )
                    continue

        if slide_paths_by_id is None:
            slide_paths_by_id = _resolve_sample_slide_paths(
                sample=sample, config=config
            )
        if slide_processor is None:
            slide_processor = _build_slide_processor(config=config)
        if model is None:
            model = _load_sish_vqvae_encoder(config=config)

        if annotation_rows is None:
            annotation_rows = resolve_sample_annotations(sample=sample, config=config)
        descriptor_parts.append(
            _resolve_slide_patch_sish_vqvae_latent(
                slide_artifact_path=artifact_path,
                retrieval_artifact_path=retrieval_artifact_path,
                slide_path=slide_paths_by_id.get(slide_id),
                bag_id=bag_id,
                slide_processor=slide_processor,
                slide_id=slide_id,
                model=model,
                descriptor_name=descriptor_name,
                config=config,
                annotation_row=annotation_rows[slide_id],
            )
        )

    if not descriptor_parts:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(descriptor_parts, axis=0).astype(np.float32, copy=False)


def load_or_create_slide_patch_sish_vqvae_latent(
    *,
    slide_artifact: FileHandleH5,
    retrieval_artifact_path: Path,
    slide_path: Path | None,
    bag_id: str,
    slide_processor: Any,
    slide_id: str,
    model: torch.nn.Module,
    config: Any,
    descriptor_name: str = SISH_VQVAE_DESCRIPTOR_NAME,
    batch_size: int = 8,
    annotation_row: dict[str, Any] | None = None,
) -> np.ndarray:
    """Load cached SISH VQ-VAE patch latents for a slide, computing them if absent."""
    expected_rows = int(tiles_io.coords_num_rows(slide_artifact, bag_id=bag_id))
    if slide_path is None or not slide_path.is_file():
        raise FileNotFoundError(
            "Missing stored SISH VQ-VAE descriptors and no source slide is "
            f"available to compute them for slide '{slide_id}' at bag_id='{bag_id}'."
        )

    if retrieval_artifact_path.is_file():
        with FileHandleH5(retrieval_artifact_path, mode="r") as retrieval_artifact:
            if descriptors_io.descriptor_exists(
                retrieval_artifact,
                tile_id=bag_id,
                descriptor_name=descriptor_name,
                expected_rows=expected_rows,
                expected_metadata=_descriptor_contract(config),
            ):
                return descriptors_io.read_descriptor(
                    retrieval_artifact,
                    tile_id=bag_id,
                    descriptor_name=descriptor_name,
                )

    descriptor_matrix = _create_slide_patch_sish_vqvae_latent(
        slide_artifact=slide_artifact,
        slide_path=slide_path,
        bag_id=bag_id,
        slide_processor=slide_processor,
        slide_id=slide_id,
        model=model,
        batch_size=batch_size,
        annotation_row=annotation_row,
        prefetch_batches=int(
            _get_config_value(
                config,
                [
                    ("experiment", "sish", "vqvae_prefetch_batches"),
                    ("sish", "vqvae_prefetch_batches"),
                ],
                default=0,
            )
        ),
    )
    with atomic_slide_artifact_write(retrieval_artifact_path) as retrieval_artifact:
        descriptors_io.write_descriptor(
            retrieval_artifact,
            tile_id=bag_id,
            descriptor_name=descriptor_name,
            descriptor_matrix=descriptor_matrix,
            metadata=_descriptor_contract(config),
        )
    return descriptor_matrix


def _resolve_slide_patch_sish_vqvae_latent(
    *,
    slide_artifact_path: Path,
    retrieval_artifact_path: Path,
    slide_path: Path | None,
    bag_id: str,
    slide_processor: Any,
    slide_id: str,
    model: torch.nn.Module,
    descriptor_name: str,
    config: Any,
    annotation_row: dict[str, Any] | None = None,
) -> np.ndarray:
    with FileHandleH5(slide_artifact_path, mode="r") as slide_artifact:
        batch_size = int(
            _get_config_value(
                config,
                [
                    ("experiment", "sish", "vqvae_batch_size"),
                    ("experiment", "SISH_metrics", "vqvae_batch_size"),
                    ("sish", "vqvae_batch_size"),
                ],
                default=8,
            )
        )
        return load_or_create_slide_patch_sish_vqvae_latent(
            slide_artifact=slide_artifact,
            retrieval_artifact_path=retrieval_artifact_path,
            slide_path=slide_path,
            bag_id=bag_id,
            slide_processor=slide_processor,
            slide_id=slide_id,
            model=model,
            descriptor_name=descriptor_name,
            batch_size=batch_size,
            config=config,
            annotation_row=annotation_row,
        )


def _create_slide_patch_sish_vqvae_latent(
    *,
    slide_artifact: FileHandleH5,
    slide_path: Path,
    bag_id: str,
    slide_processor: Any,
    slide_id: str,
    model: torch.nn.Module,
    batch_size: int,
    annotation_row: dict[str, Any] | None = None,
    prefetch_batches: int = 0,
) -> np.ndarray:
    if batch_size < 1 or prefetch_batches < 0:
        raise ValueError(
            "batch_size must be positive and prefetch_batches nonnegative."
        )
    coords = np.asarray(
        tiles_io.read_coords(slide_artifact, bag_id=bag_id), dtype=np.int32
    )
    tiling_spec = tiles_io.read_tiling_spec(slide_artifact, bag_id=bag_id)
    expected_rows = int(coords.shape[0])
    slide_wsi = WSI.from_annotation(
        annotation_row if annotation_row is not None else {"slide": slide_id},
        slide_path=slide_path,
        artifact_path=slide_artifact.path,
    )
    slide_processor.load_wsi(slide_wsi)
    latent_rows: list[np.ndarray] = []
    wait_seconds = encode_seconds = 0.0
    started = perf_counter()
    device = next(model.parameters(), torch.empty(0)).device
    logger.info(
        "VAE execution: device=%s batch_size=%d prefetch_batches=%d rows=%d bag_id=%s",
        device,
        batch_size,
        prefetch_batches,
        expected_rows,
        bag_id,
    )
    try:
        # Closing the iterator joins the reader before the slide handle is closed,
        # including when inference or image decoding raises an exception.
        with closing(
            _iter_sish_crop_batches(
                coords=coords,
                tiling_spec=tiling_spec,
                slide_processor=slide_processor,
                slide_wsi=slide_wsi,
                batch_size=batch_size,
                prefetch_batches=prefetch_batches,
            )
        ) as batches:
            while True:
                waiting = perf_counter()
                try:
                    batch_tensors = next(batches)
                except StopIteration:
                    break
                wait_seconds += perf_counter() - waiting
                encoding = perf_counter()
                latent_rows.extend(_encode_latent_batch(batch_tensors, model))
                # _encode_latent_batch copies results to CPU, synchronizing CUDA.
                encode_seconds += perf_counter() - encoding
    finally:
        slide_processor.close_wsi(slide_wsi)
    logger.info(
        "VAE timings: bag_id=%s rows=%d elapsed_s=%.3f batch_wait_s=%.3f "
        "encode_and_transfer_s=%.3f rows_per_s=%.3f",
        bag_id,
        expected_rows,
        perf_counter() - started,
        wait_seconds,
        encode_seconds,
        expected_rows / max(perf_counter() - started, 1e-9),
    )

    if len(latent_rows) != expected_rows:
        raise RuntimeError(
            "Failed to materialize VQ-VAE latents for all patches. "
            f"Expected {expected_rows}, got {len(latent_rows)}."
        )

    descriptor_matrix = np.stack(latent_rows, axis=0).astype(np.float32, copy=False)
    if descriptor_matrix.ndim != 2 or descriptor_matrix.shape[0] != expected_rows:
        raise ValueError(
            "SISH VQ-VAE descriptor matrix must have shape (N, D). "
            f"Got {descriptor_matrix.shape}."
        )
    return descriptor_matrix


def _iter_sish_crop_batches(
    *,
    coords: np.ndarray,
    tiling_spec: dict[str, Any],
    slide_processor: Any,
    slide_wsi: WSI,
    batch_size: int,
    prefetch_batches: int,
) -> Iterator[list[torch.Tensor]]:
    """Yield ordered batches of normalized CHW crops, optionally read ahead.

    Inputs are source coordinates (N, >=2), source geometry, an open slide,
    and positive batch size. Zero prefetch keeps synchronous reads. A positive
    depth bounds outstanding batches and uses one reader, so the slide handle
    is never accessed concurrently. Each tensor has shape (3, 1024, 1024).

    Example:
        ``batches = _iter_sish_crop_batches(..., batch_size=8, prefetch_batches=2)``.
    """
    if batch_size < 1 or prefetch_batches < 0:
        raise ValueError(
            "batch_size must be positive and prefetch_batches nonnegative."
        )

    def prepare(rows: np.ndarray) -> list[torch.Tensor]:
        """Normalize ordered source rows to float32 crop tensors in [-1, 1]."""
        tensors = []
        for row in rows:
            patch = read_canonical_sish_crop(
                slide_processor=slide_processor,
                wsi=slide_wsi,
                x_level0=int(row[0]),
                y_level0=int(row[1]),
                source_tile_px=int(tiling_spec["tile_px"]),
                source_tile_mpp=float(tiling_spec["tile_mpp"]),
            )
            patch_array = np.asarray(patch, dtype=np.uint8)
            if patch_array.ndim != 3 or patch_array.shape[2] != 3:
                raise ValueError(
                    f"Patch RGB reads must have shape (H,W,3). Got {patch_array.shape}."
                )
            tensor = torch.from_numpy(patch_array).permute(2, 0, 1).float() / 255.0
            tensors.append((2.0 * tensor) - 1.0)
        return tensors

    chunks = (
        coords[start : start + batch_size]
        for start in range(0, len(coords), batch_size)
    )
    if prefetch_batches == 0:
        for rows in chunks:
            yield prepare(rows)
        return

    # Futures are consumed in coordinate order. Only this single reader touches
    # the slide; the caller performs inference concurrently on the main thread.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vae-crops") as reader:
        pending = deque()
        try:
            for _ in range(prefetch_batches):
                rows = next(chunks, None)
                if rows is None:
                    break
                pending.append(reader.submit(prepare, rows))
            while pending:
                batch = pending.popleft().result()
                rows = next(chunks, None)
                if rows is not None:
                    pending.append(reader.submit(prepare, rows))
                yield batch
        finally:
            for future in pending:
                future.cancel()


def _encode_latent_batch(
    batch_tensors: list[torch.Tensor],
    model: torch.nn.Module,
) -> list[np.ndarray]:
    device = next(model.parameters()).device
    with torch.no_grad():
        batch = torch.stack(batch_tensors, dim=0).to(device)
        latents = model(batch).detach().cpu().numpy()
    latents = np.asarray(latents)
    return [latent.reshape(-1).astype(np.float32, copy=False) for latent in latents]


def _load_sish_vqvae_encoder(*, config: Any) -> torch.nn.Module:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_sish_vqvae_encoder(config=config, device=device)


def _descriptor_contract(config: Any | None) -> dict[str, object]:
    """Return the VQ-VAE cache contract for an optional SISH config.

    Output:
        Canonical crop attributes plus configured checkpoint/codebook paths.

    Example:
        ``_descriptor_contract(config)["crop_mpp"] == 0.5``.
    """
    checkpoint = (
        configured_sish_asset_path(config=config, asset="vqvae_checkpoint")
        if config is not None
        else None
    )
    codebook = (
        configured_sish_asset_path(config=config, asset="codebook_semantic")
        if config is not None
        else None
    )
    return sish_descriptor_contract(
        checkpoint_path=str(checkpoint) if checkpoint is not None else None,
        codebook_path=str(codebook) if codebook is not None else None,
    )


def _get_config_value(
    source: Any,
    candidate_paths: list[tuple[str, ...]],
    *,
    default: Any,
) -> Any:
    for path in candidate_paths:
        current = source
        for key in path:
            if current is None:
                break
            if isinstance(current, dict):
                current = current.get(key)
            else:
                current = getattr(current, key, None)
        if current is not None:
            return current
    return default
