"""Nivel 3 (opcional) — U-Net ligera sobre parches 64x64 con checkpoints en Drive."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from lemna.config import UnetConfig
from lemna.constants import CLASS_IDS, IGNORE_CLASS_ID, MASK_NODATA_VALUE
from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def build_unet(unet_cfg: UnetConfig) -> Any:
    """Construye una arquitectura U-Net usando ``segmentation-models-pytorch``.

    Parameters
    ----------
    unet_cfg : UnetConfig
        Configuración de encoder, pesos, bandas de entrada y número de clases.

    Returns
    -------
    torch.nn.Module
        Modelo U-Net listo para entrenamiento.
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "Nivel 3 requiere torch y segmentation-models-pytorch. "
            "Instale en Colab con: pip install torch segmentation-models-pytorch"
        ) from exc

    return smp.Unet(
        encoder_name=unet_cfg.encoder_name,
        encoder_weights=unet_cfg.encoder_weights,
        in_channels=len(unet_cfg.input_bands),
        classes=unet_cfg.num_classes,
    )


def train_unet(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    unet_cfg: UnetConfig,
    checkpoint_dir: Path,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Entrena la U-Net guardando ``best.pt`` y ``last.pt`` en ``checkpoint_dir``.

    Parameters
    ----------
    train_x, val_x : np.ndarray
        Parches de entrada ``float32`` con forma ``(N, C, 64, 64)``.
    train_y, val_y : np.ndarray
        Máscaras ``uint8`` con forma ``(N, 64, 64)`` y ``255`` como clase ignorada.
    unet_cfg : UnetConfig
        Hiperparámetros de entrenamiento N3.
    checkpoint_dir : Path
        Carpeta destino ``models/n3/<run_id>/``.
    random_seed : int, optional
        Semilla reproducible para PyTorch.

    Returns
    -------
    dict
        Resumen con ``best_val_loss``, rutas ``best_checkpoint`` y ``last_checkpoint``.
    """
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet(unet_cfg).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y.astype(np.int64))),
        batch_size=unet_cfg.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y.astype(np.int64))),
        batch_size=unet_cfg.batch_size,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_CLASS_ID)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=unet_cfg.learning_rate,
        weight_decay=unet_cfg.weight_decay,
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, unet_cfg.epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            if torch.rand(1).item() > 0.5:
                batch_x = torch.flip(batch_x, dims=[3])
                batch_y = torch.flip(batch_y, dims=[2])
            if torch.rand(1).item() > 0.5:
                batch_x = torch.flip(batch_x, dims=[2])
                batch_y = torch.flip(batch_y, dims=[1])

            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                val_loss_sum += float(criterion(model(batch_x), batch_y).item()) * len(batch_x)
        val_loss = val_loss_sum / max(1, len(val_x))

        torch.save(model.state_dict(), last_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1
            if patience_counter >= unet_cfg.early_stopping_patience:
                logger.info("Early stopping en época %d (best_val_loss=%.4f)", epoch, best_val_loss)
                break

    return {
        "best_val_loss": best_val_loss,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "device": str(device),
    }


def predict_unet_patches(
    checkpoint_path: Path | str,
    patches_x: np.ndarray,
    unet_cfg: UnetConfig,
) -> np.ndarray:
    """Predice mapas de clase ``(N, P, P)`` sobre un conjunto de parches."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet(unet_cfg).to(device)
    state = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(state)
    model.eval()

    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(patches_x), unet_cfg.batch_size):
            batch = torch.from_numpy(patches_x[i : i + unet_cfg.batch_size]).to(device)
            logits = model(batch)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8))
    return np.concatenate(preds, axis=0) if preds else np.empty((0, *patches_x.shape[2:]), dtype=np.uint8)


def predict_unet_scene(
    checkpoint_path: Path | str,
    image_chw: np.ndarray,
    water_mask: np.ndarray,
    cloud_mask: np.ndarray,
    unet_cfg: UnetConfig,
    *,
    patch_size_px: int = 64,
    stride_px: int = 32,
    restrict_lemna_to_water: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Segmenta una escena completa con U-Net promediando probabilidades en solapamientos."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet(unet_cfg).to(device)
    state = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(state)
    model.eval()

    _, height, width = image_chw.shape
    prob_sum = np.zeros((unet_cfg.num_classes, height, width), dtype=np.float32)
    count_map = np.zeros((height, width), dtype=np.float32)

    row_starts = sorted({*range(0, max(1, height - patch_size_px + 1), stride_px), max(0, height - patch_size_px)})
    col_starts = sorted({*range(0, max(1, width - patch_size_px + 1), stride_px), max(0, width - patch_size_px)})

    clean_img = np.nan_to_num(image_chw, nan=0.0).astype(np.float32)
    with torch.no_grad():
        for row in row_starts:
            for col in col_starts:
                patch = clean_img[:, row : row + patch_size_px, col : col + patch_size_px]
                tensor = torch.from_numpy(patch[None, ...]).to(device)
                probs = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]
                prob_sum[:, row : row + patch_size_px, col : col + patch_size_px] += probs
                count_map[row : row + patch_size_px, col : col + patch_size_px] += 1.0

    avg_probs = prob_sum / np.maximum(count_map[None, ...], 1.0)
    raw_class_map = np.argmax(avg_probs, axis=0).astype(np.uint8)

    valid_domain = np.isfinite(image_chw[0]) & (cloud_mask == 0)
    class_map = np.full((height, width), MASK_NODATA_VALUE, dtype=np.uint8)
    lemna_mask = np.full((height, width), MASK_NODATA_VALUE, dtype=np.uint8)

    class_map[valid_domain] = raw_class_map[valid_domain]
    class_map[cloud_mask == 1] = CLASS_IDS["cloud_shadow"]

    lemna_mask[valid_domain] = 0
    is_lemna = valid_domain & (raw_class_map == CLASS_IDS["lemna"])
    if restrict_lemna_to_water:
        is_lemna = is_lemna & (water_mask == 1)
    lemna_mask[is_lemna] = 1
    return class_map, lemna_mask
