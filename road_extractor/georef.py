"""Optional image georeferencing without changing extraction pixels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class GeoReference:
    """Affine pixel transform and coordinate-space description.

    ``transform`` follows the six-value world-file/Affine order
    ``a, b, c, d, e, f``: x=a*px+b*py+c, y=d*px+e*py+f.
    """

    transform: tuple[float, float, float, float, float, float] | None = None
    crs: str | None = None
    source: str = "pixel"
    bounds: tuple[float, float, float, float] | None = None

    @property
    def coordinate_space(self) -> str:
        if self.transform is None:
            return "pixel"
        if self.crs:
            return "geographic"
        return "world"

    def pixel_to_coordinate(self, x: float, y: float) -> tuple[float, float] | None:
        if self.transform is None:
            return None
        a, b, c, d, e, f = self.transform
        return (a * x + b * y + c, d * x + e * y + f)


def _read_world_file(path: Path) -> tuple[float, float, float, float, float, float] | None:
    try:
        values = [float(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return None
    return tuple(values[:6]) if len(values) >= 6 else None  # type: ignore[return-value]


def _world_file_candidates(image_path: Path) -> Iterable[Path]:
    stem = image_path.with_suffix("")
    for suffix in (".jgw", ".JGW", ".wld", ".WLD", ".tfw", ".TFW"):
        yield stem.with_suffix(suffix)


def _normalise_bounds(bounds) -> tuple[float, float, float, float] | None:
    if bounds is None:
        return None
    try:
        west, south, east, north = (float(value) for value in bounds)
    except (TypeError, ValueError):
        return None
    if east <= west or north <= south:
        return None
    return west, south, east, north


def resolve_georeference(
    image_path: str | Path,
    width: int,
    height: int,
    *,
    bounds=None,
    crs: str | None = None,
    transform=None,
) -> GeoReference:
    """Resolve explicit bounds, GeoTIFF metadata, or a sidecar world file.

    A world file has no CRS field. If a same-stem ``.prj`` exists it is used;
    otherwise the optional ``georef_crs`` should be supplied for projected
    data; absent that, the common JPEG-world-file convention is treated as
    EPSG:4326 so the stored lon/lat values can be displayed.
    """
    image_path = Path(image_path)
    normalised_bounds = _normalise_bounds(bounds)
    if normalised_bounds and width > 0 and height > 0:
        west, south, east, north = normalised_bounds
        return GeoReference(
            transform=(
                (east - west) / width,
                0.0,
                west,
                0.0,
                (south - north) / height,
                north,
            ),
            crs=crs or "EPSG:4326",
            source="bounds",
            bounds=normalised_bounds,
        )

    if transform and len(transform) >= 6:
        return GeoReference(tuple(float(v) for v in transform[:6]), crs, "metadata")

    if image_path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio
            with rasterio.open(image_path) as dataset:
                tif_transform = tuple(float(v) for v in list(dataset.transform)[:6])
                tif_crs = dataset.crs.to_string() if dataset.crs else None
                if tif_transform and tif_crs:
                    return GeoReference(tif_transform, tif_crs, "geotiff")
        except Exception:
            pass

    for world_path in _world_file_candidates(image_path):
        world_transform = _read_world_file(world_path)
        if world_transform:
            prj_path = world_path.with_suffix(".prj")
            world_crs = crs or "EPSG:4326"
            if prj_path.exists():
                try:
                    world_crs = prj_path.read_text(encoding="utf-8").strip() or None
                except OSError:
                    pass
            return GeoReference(world_transform, world_crs, "world_file")

    return GeoReference()


def georef_to_dict(georef: GeoReference) -> dict:
    return {
        "coordinate_space": georef.coordinate_space,
        "source": georef.source,
        "crs": georef.crs,
        "transform": list(georef.transform) if georef.transform else None,
        "bounds": list(georef.bounds) if georef.bounds else None,
    }

