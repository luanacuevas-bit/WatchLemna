"""Utilidades de logging común para todos los módulos del paquete lemna."""

from __future__ import annotations

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configura el formato y nivel global de logging del proyecto.

    Parameters
    ----------
    level : int, optional
        Nivel de severidad del módulo ``logging`` (por defecto ``logging.INFO``).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    """Devuelve un logger configurado con el nombre del módulo solicitante.

    Parameters
    ----------
    name : str
        Nombre del módulo (normalmente ``__name__``).

    Returns
    -------
    logging.Logger
        Instancia de logger lista para usar.
    """
    return logging.getLogger(name)
