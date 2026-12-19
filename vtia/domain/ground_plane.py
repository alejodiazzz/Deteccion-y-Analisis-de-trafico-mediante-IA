"""Planar mapping for a fixed camera, with no extrapolation beyond the controls."""

from dataclasses import dataclass
from math import isfinite
import cv2
import numpy as np
import yaml


@dataclass
class GroundPlane:
    config: dict
    matrix: np.ndarray
    hull: np.ndarray
    rms_m: float

    @classmethod
    def load(cls, text, size):
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError("Archivo YAML no válido.") from exc
        return cls.fit(data, size)

    @classmethod
    def fit(cls, data, size):
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("camera"), str)
            or not data["camera"].strip()
        ):
            raise ValueError("Indica el nombre de la cámara.")
        if data.get("resolution") != list(size) or min(size) <= 0:
            raise ValueError("La resolución de calibración no coincide con el video.")
        try:
            px = np.asarray(data["pixels"], dtype=float)
            xy = np.asarray(data["meters"], dtype=float)
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise ValueError("Se requieren pares de coordenadas válidas.") from exc
        if px.ndim != 2 or px.shape[1] != 2 or len(px) < 4 or px.shape != xy.shape:
            raise ValueError("Usa cuatro o más pares de puntos correspondientes.")
        if (
            not np.isfinite(px).all()
            or not np.isfinite(xy).all()
            or (px < 0).any()
            or (px > size).any()
        ):
            raise ValueError("Hay coordenadas inválidas o fuera de la imagen.")
        for points in (px, xy):
            if (
                len(np.unique(points, axis=0)) != len(px)
                or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2
            ):
                raise ValueError("Evita puntos repetidos o alineados.")
        hull = cv2.convexHull(px.astype(np.float32))
        if len(hull) < 4 or cv2.contourArea(hull) < 16:
            raise ValueError(
                "El área debe tener al menos cuatro vértices bien separados."
            )
        matrix, _ = cv2.findHomography(px, xy, 0)
        if (
            matrix is None
            or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) < 3
        ):
            raise ValueError("No se puede calcular la homografía con esos puntos.")
        proj = np.column_stack((px, np.ones(len(px)))) @ matrix.T
        if not ((proj[:, 2] > 1e-9).all() or (proj[:, 2] < -1e-9).all()):
            raise ValueError("Revisa el orden de las esquinas y el horizonte.")
        errors = np.linalg.norm(proj[:, :2] / proj[:, 2, None] - xy, axis=1)
        rms = float(np.sqrt(np.mean(errors**2)))
        if not isfinite(rms) or rms > 0.05 * np.linalg.norm(np.ptp(xy, axis=0)):
            raise ValueError("Las referencias no concuerdan con un único plano.")
        return cls(data, matrix, hull, rms)

    def project(self, x, y):
        if (
            not isfinite(x)
            or not isfinite(y)
            or cv2.pointPolygonTest(self.hull, (float(x), float(y)), False) < 0
        ):
            return None
        u, v, w = self.matrix @ (x, y, 1.0)
        if abs(w) < 1e-9:
            return None
        return float(u / w), float(v / w)

    def dump(self):
        return yaml.safe_dump(self.config, allow_unicode=True, sort_keys=False)
