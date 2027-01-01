"""
Helper functions for determining spatial attributes.
"""

import copy
import math
import warnings
from collections.abc import Hashable
from typing import Any, Iterable, Optional, Union

import numpy
import rasterio.errors
import rasterio.mask
import rasterio.warp
import rasterio.windows
import xarray
from affine import Affine
from rasterio.control import GroundControlPoint
from rasterio.dtypes import dtype_rev
from rasterio.features import geometry_mask

from rioxarray._io_utils import (
    _NODATA_DTYPE_MAP,
    FILL_VALUE_NAMES,
    UNWANTED_RIO_ATTRS,
    _ensure_warped_vrt,
)
from rioxarray.exceptions import MissingSpatialDimensionError, NoDataInBounds

DEFAULT_GRID_MAP = "spatial_ref"


class RasterioDatasetDuck:
    """
    This class is to provide the attributes and methods necessary
    to make the :func:`rasterio.merge.merge` and :func:`rasterio.mask.geometry_window` functions think that
    the :obj:`xarray.DataArray` is a :obj:`rasterio.io.DatasetReader`.
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(self, xds: xarray.DataArray):
        self._xds = xds
        self.crs = xds.rio.crs
        self.bounds = xds.rio.bounds(recalc=True)
        self.count = int(xds.rio.count)
        self.width = int(xds.rio.width)
        self.height = int(xds.rio.height)
        self.dtypes = [xds.dtype]
        self.name = xds.name
        self.nodatavals = [xds.rio.nodata]
        res = xds.rio.resolution(recalc=True)
        self.res = (abs(res[0]), abs(res[1]))
        self.transform = xds.rio.transform(recalc=True)
        # profile is only used for writing to a file.
        # This never happens with rioxarray merge.
        self.profile: dict = {}

    def colormap(self, *args, **kwargs) -> None:
        """
        colormap is only used for writing to a file.
        This never happens with rioxarray merge.
        """
        # pylint: disable=unused-argument
        return None

    def read(self, window, out_shape, *args, **kwargs) -> numpy.ma.MaskedArray:
        # pylint: disable=unused-argument
        """
        This method is meant to be used by the rasterio.merge.merge function.
        """
        data_window = self._xds.rio.isel_window(window)
        if data_window.shape != out_shape:
            # in this section, the data is geographically the same
            # however it is not the same dimensions as requested
            # so need to resample to the requested shape
            if len(out_shape) == 3:
                _, out_height, out_width = out_shape
            else:
                out_height, out_width = out_shape
            data_window = self._xds.rio.reproject(
                self._xds.rio.crs,
                transform=self.transform,
                shape=(out_height, out_width),
            )

        nodata = self.nodatavals[0]
        mask: bool | xarray.DataArray | numpy.ndarray = False
        fill_value = None
        if nodata is not None and numpy.isnan(nodata):
            mask = numpy.isnan(data_window)
        elif nodata is not None:
            mask = data_window == nodata
            fill_value = nodata

        # make sure the returned shape matches
        # the expected shape. This can be the case
        # when the xarray dataset was squeezed to 2D beforehand
        if len(out_shape) == 3 and len(data_window.shape) == 2:
            data_window = data_window.expand_dims()

        return numpy.ma.array(
            data_window, mask=mask, fill_value=fill_value, dtype=self.dtypes[0]
        )


def _affine_has_rotation(affine: Affine) -> bool:
    """
    Determine if the affine has rotation.

    Parameters
    ----------
    affine: :obj:`affine.Affine`
        The affine of the grid.

    Returns
    -------
    bool
    """
    return affine.b == affine.d != 0


def _resolution(affine: Affine) -> tuple[float, float]:
    """
    Determine if the resolution of the affine.
    If it has rotation, the sign of the resolution is lost.

    Based on: https://github.com/mapbox/rasterio/blob/6185a4e4ad72b5669066d2d5004bf46d94a6d298/rasterio/_base.pyx#L943-L951

    Parameters
    ----------
    affine: :obj:`affine.Affine`
        The affine of the grid.


    Returns
    --------
    x_resolution: float
        The X resolution of the affine.
    y_resolution: float
        The Y resolution of the affine.
    """
    if not _affine_has_rotation(affine):
        return affine.a, affine.e
    return (
        math.sqrt(affine.a**2 + affine.d**2),
        math.sqrt(affine.b**2 + affine.e**2),
    )


def affine_to_coords(
    affine: Affine, width: int, height: int, *, x_dim: str = "x", y_dim: str = "y"
) -> dict[str, numpy.ndarray]:
    """Generate 1d pixel centered coordinates from affine.

    Based on code from the xarray rasterio backend.

    Parameters
    ----------
    affine: :obj:`affine.Affine`
        The affine of the grid.
    width: int
        The width of the grid.
    height: int
        The height of the grid.
    x_dim: str, optional
        The name of the X dimension. Default is 'x'.
    y_dim: str, optional
        The name of the Y dimension. Default is 'y'.

    Returns
    -------
    dict: x and y coordinate arrays.

    """
    transform: Any = affine @ affine.translation(0.5, 0.5)
    if affine.is_rectilinear and not _affine_has_rotation(affine):
        x_coords, _ = transform @ (numpy.arange(width), numpy.zeros(width))  # type: ignore[operator]
        _, y_coords = transform @ (numpy.zeros(height), numpy.arange(height))  # type: ignore[operator]
    else:
        x_coords, y_coords = transform @ numpy.meshgrid(  # type: ignore[operator]
            numpy.arange(width),
            numpy.arange(height),
        )
    return {y_dim: y_coords, x_dim: x_coords}


def _generate_spatial_coords(
    *, affine: Affine, width: int, height: int
) -> dict[Hashable, Any]:
    """get spatial coords in new transform"""
    new_spatial_coords = affine_to_coords(affine, width, height)
    if new_spatial_coords["x"].ndim == 1:
        return {
            "x": xarray.IndexVariable("x", new_spatial_coords["x"]),
            "y": xarray.IndexVariable("y", new_spatial_coords["y"]),
        }
    return {
        "xc": (("y", "x"), new_spatial_coords["x"]),
        "yc": (("y", "x"), new_spatial_coords["y"]),
    }


def _get_nonspatial_coords(
    src_data_array: Union[xarray.DataArray, xarray.Dataset],
) -> dict[Hashable, Union[xarray.Variable, xarray.IndexVariable]]:
    coords: dict[Hashable, Union[xarray.Variable, xarray.IndexVariable]] = {}
    for coord in set(src_data_array.coords) - {
        src_data_array.rio.x_dim,
        src_data_array.rio.y_dim,
        DEFAULT_GRID_MAP,
    }:
        # skip 2D spatial coords
        if (
            src_data_array.rio.x_dim in src_data_array[coord].dims
            and src_data_array.rio.y_dim in src_data_array[coord].dims
        ):
            continue
        if src_data_array[coord].ndim == 1:
            coords[coord] = xarray.IndexVariable(
                src_data_array[coord].dims,
                src_data_array[coord].values,
                src_data_array[coord].attrs,
            )
        else:
            coords[coord] = xarray.Variable(
                src_data_array[coord].dims,
                src_data_array[coord].values,
                src_data_array[coord].attrs,
            )
    return coords


def _make_coords(
    *,
    src_data_array: Union[xarray.DataArray, xarray.Dataset],
    dst_affine: Affine,
    dst_width: int,
    dst_height: int,
    force_generate: bool = False,
) -> dict[Hashable, Any]:
    """Generate the coordinates of the new projected `xarray.DataArray`"""
    coords = _get_nonspatial_coords(src_data_array)
    if (
        force_generate
        or (
            src_data_array.rio.x_dim in src_data_array.coords
            and src_data_array.rio.y_dim in src_data_array.coords
        )
        or ("xc" in src_data_array.coords and "yc" in src_data_array.coords)
    ):
        new_coords = _generate_spatial_coords(
            affine=dst_affine, width=dst_width, height=dst_height
        )
        new_coords.update(coords)
        return new_coords
    return coords


def _get_data_var_message(obj: Union[xarray.DataArray, xarray.Dataset]) -> str:
    """
    Get message for named data variables.
    """
    try:
        return f" Data variable: {obj.name}" if obj.name else ""
    except AttributeError:
        return ""


def _get_spatial_dims(
    obj: Union[xarray.Dataset, xarray.DataArray], *, var: Union[Any, Hashable]
) -> tuple[Hashable, Hashable]:
    """
    Retrieve the spatial dimensions of the dataset
    """
    try:
        return obj[var].rio.x_dim, obj[var].rio.y_dim
    except MissingSpatialDimensionError as err:
        try:
            obj[var].rio.set_spatial_dims(
                x_dim=obj.rio.x_dim, y_dim=obj.rio.y_dim, inplace=True
            )
            return obj.rio.x_dim, obj.rio.y_dim
        except MissingSpatialDimensionError:
            raise err from None


def _has_spatial_dims(
    obj: Union[xarray.Dataset, xarray.DataArray], *, var: Union[Any, Hashable]
) -> bool:
    """
    Check to see if the variable in the Dataset has spatial dimensions
    """
    try:
        # pylint: disable=pointless-statement
        _get_spatial_dims(obj, var=var)
    except MissingSpatialDimensionError:
        return False
    return True


def _order_bounds(
    *,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    resolution_x: float,
    resolution_y: float,
) -> tuple[float, float, float, float]:
    """
    Make sure that the bounds are in the correct order
    """
    if resolution_y < 0:
        top = maxy
        bottom = miny
    else:
        top = miny
        bottom = maxy
    if resolution_x < 0:
        left = maxx
        right = minx
    else:
        left = minx
        right = maxx

    return left, bottom, right, top


def _convert_gcps_to_geojson(
    gcps: Iterable[GroundControlPoint],
) -> dict:
    """
    Convert GCPs to geojson.

    Parameters
    ----------
    gcps: The list of GroundControlPoint instances.

    Returns
    -------
    A FeatureCollection dict.
    """

    def _gcp_coordinates(gcp):
        if gcp.z is None:
            return [gcp.x, gcp.y]
        return [gcp.x, gcp.y, gcp.z]

    features = [
        {
            "type": "Feature",
            "properties": {
                "id": gcp.id,
                "info": gcp.info,
                "row": gcp.row,
                "col": gcp.col,
            },
            "geometry": {"type": "Point", "coordinates": _gcp_coordinates(gcp)},
        }
        for gcp in gcps
    ]
    return {"type": "FeatureCollection", "features": features}


def _convert_str_to_resampling(name: str) -> rasterio.warp.Resampling:
    """
    Convert from string to rasterio.warp.Resampling enum, raises ValueError on bad input.

    Parameters
    ----------
    name: str
        The string to convert.

    Returns
    -------
    :obj:`rasterio.warp.Resampling`
    """
    try:
        return getattr(rasterio.warp.Resampling, name.lower())
    except AttributeError:
        raise ValueError(f"Bad resampling parameter: {name}") from None


def _generate_attrs(
    *, src_data_array: xarray.DataArray, dst_nodata: Optional[float]
) -> dict[str, Any]:
    # add original attributes
    new_attrs = copy.deepcopy(src_data_array.attrs)
    # remove all nodata information
    for unwanted_attr in FILL_VALUE_NAMES + UNWANTED_RIO_ATTRS:
        new_attrs.pop(unwanted_attr, None)

    # add nodata information
    fill_value = dst_nodata if dst_nodata is not None else src_data_array.rio.nodata
    if src_data_array.rio.encoded_nodata is None and fill_value is not None:
        new_attrs["_FillValue"] = fill_value

    return new_attrs


def _add_attrs_proj(
    *, new_data_array: xarray.DataArray, src_data_array: xarray.DataArray
) -> xarray.DataArray:
    """Make sure attributes and projection correct"""
    from rioxarray._convention._core import (  # pylint: disable=import-outside-toplevel,cyclic-import
        clean_convention,
    )

    # make sure dimension information is preserved
    if new_data_array.rio._x_dim is None:
        new_data_array.rio._x_dim = src_data_array.rio.x_dim
    if new_data_array.rio._y_dim is None:
        new_data_array.rio._y_dim = src_data_array.rio.y_dim

    # make sure attributes preserved
    new_attrs = _generate_attrs(
        src_data_array=src_data_array, dst_nodata=new_data_array.rio.nodata
    )
    # remove fill value if it already exists in the encoding
    # this is for data arrays pulling the encoding from a
    # source data array instead of being generated anew.
    if "_FillValue" in new_data_array.encoding:
        new_attrs.pop("_FillValue", None)
    new_data_array.rio.set_attrs(new_attrs, inplace=True)
    # make sure encoding added
    encoded_encoded_nodata = new_data_array.rio.encoded_nodata
    new_data_array.encoding = src_data_array.encoding.copy()
    if encoded_encoded_nodata is not None:
        new_data_array.rio.write_nodata(
            encoded_encoded_nodata, encoded=True, inplace=True
        )
    # cache spatial metadata
    new_transform = new_data_array.rio._cached_transform()
    # clean convention metadata before writing the projection
    new_data_array = clean_convention(new_data_array)
    # make sure projection metadata is added
    new_data_array = (
        new_data_array.rio.write_crs(
            src_data_array.rio.crs,
            grid_mapping_name=src_data_array.rio.grid_mapping,
            inplace=True,
        )
        .rio.set_spatial_dims(
            x_dim=src_data_array.rio.x_dim,
            y_dim=src_data_array.rio.y_dim,
            inplace=True,
        )
        .rio.write_coordinate_system(inplace=True)
    )
    # write cached transform for edge cases where cached
    # resolution is required to re-calculate the transform
    # (e.g. 1-dimensional rasters) or for rasters without coordinates.
    if new_transform is not None:
        new_data_array = new_data_array.rio.write_transform(new_transform, inplace=True)
    # re-calculate transform in case bounds changed
    return new_data_array.rio.write_transform(inplace=True)


def _make_dst_affine(
    *,
    src_data_array: xarray.DataArray,
    src_crs: rasterio.crs.CRS,
    dst_crs: rasterio.crs.CRS,
    dst_resolution: Optional[Union[float, tuple[float, float]]] = None,
    dst_shape: Optional[tuple[float, float]] = None,
    **kwargs,
):
    """Determine the affine of the new projected `xarray.DataArray`"""
    src_bounds: tuple[float, float, float, float] | tuple[()] = ()
    if (
        "gcps" not in kwargs
        and "rpcs" not in kwargs
        and "src_geoloc_array" not in kwargs
    ):
        src_bounds = src_data_array.rio.bounds()
    src_height, src_width = src_data_array.rio.shape
    dst_height, dst_width = dst_shape if dst_shape is not None else (None, None)
    # pylint: disable=isinstance-second-argument-not-valid-type
    if isinstance(dst_resolution, Iterable):
        dst_resolution = tuple(abs(res_val) for res_val in dst_resolution)  # type: ignore
    elif dst_resolution is not None:
        dst_resolution = abs(dst_resolution)  # type: ignore

    for key, value in (
        ("resolution", dst_resolution),
        ("dst_height", dst_height),
        ("dst_width", dst_width),
    ):
        if value is not None:
            kwargs[key] = value
    dst_affine, dst_width, dst_height = rasterio.warp.calculate_default_transform(
        src_crs,
        dst_crs,
        src_width,
        src_height,
        *src_bounds,
        **kwargs,
    )
    return dst_affine, dst_width, dst_height


def _mask_and_scale(
    *, out_image, rio_dataset, out_nodata, encoding
) -> xarray.DataArray:
    """
    Apply masking and scaling to the numpy array based on its encoded nodata and scale/offset attributes.
    """
    if out_nodata is not None and not numpy.isnan(out_nodata):
        if out_image.dtype.kind != "f":
            out_image = out_image.astype(numpy.float64)
        out_image[out_image == out_nodata] = numpy.nan

    need_to_scale = (
        {"offsets", "scales", "scale_factor", "add_offset"} & set(encoding)
    ) and (
        any(scale != 1 for scale in rio_dataset.scales)
        or any(offset != 0 for offset in rio_dataset.offsets)
    )
    if not need_to_scale:
        return out_image

    if out_image.dtype.kind != "f":
        out_image = out_image.astype(numpy.float64)
    for iii, band_iii in enumerate(numpy.atleast_1d(rio_dataset.indexes) - 1):
        if rio_dataset.scales[band_iii] == 1 and rio_dataset.offsets[band_iii] == 0:
            continue
        out_image[iii] = (
            out_image[iii] * rio_dataset.scales[band_iii]
            + rio_dataset.offsets[band_iii]
        )
    return out_image


def _get_clip_mask(*, dataset, geometries, invert, all_touched):
    return geometry_mask(
        geometries=geometries,
        out_shape=(int(dataset.rio.height), int(dataset.rio.width)),
        transform=dataset.rio.transform(recalc=True),
        invert=not invert,
        all_touched=all_touched,
    )


def _clip_to_data(*, dataset, clip_mask):
    dataset.rio.set_spatial_dims(
        x_dim=dataset.rio.x_dim, y_dim=dataset.rio.y_dim, inplace=True
    )
    return dataset.rio.isel_window(
        rasterio.windows.get_data_window(numpy.ma.masked_array(clip_mask, ~clip_mask))
    )


def _clip_from_disk(
    xds: xarray.DataArray,
    *,
    geometries: Iterable,
    all_touched: bool,
    drop: bool,
    invert: bool,
) -> Optional[xarray.DataArray]:
    """
    clip from disk if the file object is available
    """
    try:
        rio_dataset = _ensure_warped_vrt(
            xds.rio._manager.acquire(), xds.rio._vrt_params  # type: ignore[union-attr]
        )
    except AttributeError:
        warnings.warn("File object not available, clipping in-memory.")
        return None

    out_nodata = (
        _NODATA_DTYPE_MAP.get(dtype_rev[rio_dataset.dtypes[0]])
        if rio_dataset.nodata is None
        else None
    )
    out_image, out_transform = rasterio.mask.mask(
        rio_dataset,
        geometries,
        all_touched=all_touched,
        invert=invert,
        crop=drop,
        nodata=out_nodata,
    )

    # Checking if the data is masked or scaled:
    # - If the data type changed from the original file as an integer to the
    #   data represented as float, the data has been masked or scaled.
    #   The file handle would be lost if the user performed the data type
    #   change manually. There shouldn't be a real scenario with storing scaled data
    #   as a floating point as the reason for scaling the data is to store it in the
    #   smaller integer data types to compress the data.
    # - 'rio.encoded_nodata' checks if the data is masked (i.e. _FillValue),
    #   but it is not present if the data is missing a nodata value.
    #   If the file is missing a nodata value and is floating point,
    #   NaN is the default _FillValue, which is the nodata value if
    #   the data were masked and scaled.
    #   Due to this, no benefit is gained from masking the data.
    mask_and_scale = xds.rio.encoded_nodata is not None or (
        out_image.dtype.kind in ("i", "u") and xds.dtype.kind == "f"
    )
    if mask_and_scale:
        out_image = _mask_and_scale(
            out_image=out_image,
            rio_dataset=rio_dataset,
            out_nodata=out_nodata if out_nodata is not None else rio_dataset.nodata,
            encoding=xds.encoding,
        )
    height, width = out_image.shape[-2:]
    cropped_ds = xarray.DataArray(
        name=xds.name,
        data=out_image,
        coords=_make_coords(
            src_data_array=xds,
            dst_affine=out_transform,
            dst_width=width,
            dst_height=height,
        ),
        dims=xds.dims,
        attrs=xds.attrs.copy(),
    ).rio.write_transform(out_transform, inplace=True)
    cropped_ds.encoding = xds.encoding.copy()
    if out_nodata is not None:
        cropped_ds = cropped_ds.rio.write_nodata(
            out_nodata, encoded=mask_and_scale, inplace=True
        )
        warnings.warn(
            f"Nodata value not found. Using default nodata value: {out_nodata}.{_get_data_var_message(xds)}"
        )
    if drop:
        # clip to the valid data region
        cropped_ds.rio.set_spatial_dims(
            x_dim=xds.rio.x_dim, y_dim=xds.rio.y_dim, inplace=True
        )
        clip_mask = _get_clip_mask(
            dataset=cropped_ds,
            geometries=geometries,
            invert=invert,
            all_touched=all_touched,
        )
        cropped_ds = _clip_to_data(dataset=cropped_ds, clip_mask=clip_mask)
    return cropped_ds


def _clip_xarray(
    xds: xarray.DataArray,
    *,
    geometries: Iterable,
    all_touched: bool,
    drop: bool,
    invert: bool,
    mask_cache: Optional[dict] = None,
) -> xarray.DataArray:
    """
    clip the xarray DataArray
    """
    window = clip_mask = None
    if mask_cache is not None:
        grid = (
            xds.rio.x_dim,
            xds.rio.y_dim,
            xds.rio.shape,
            xds.rio.transform(recalc=True),
            xds.rio.crs,
        )
        window, clip_mask = mask_cache.get(grid, (None, None))

    if clip_mask is None and drop and not invert:
        # if drop is true, crop the data to reduce memory usage and data loading
        try:
            window = rasterio.mask.geometry_window(
                dataset=RasterioDatasetDuck(xds), shapes=geometries
            )
        except rasterio.errors.WindowError as err:
            raise NoDataInBounds(
                f"No data found in bounds.{_get_data_var_message(xds)}"
            ) from err
    cropped_ds = xds if window is None else xds.rio.isel_window(window)

    if clip_mask is None:
        clip_mask = _get_clip_mask(
            dataset=cropped_ds,
            geometries=geometries,
            invert=invert,
            all_touched=all_touched,
        )
        if mask_cache is not None:
            # Keep only one raster-sized mask for the duration of Dataset.clip.
            mask_cache.clear()
            mask_cache[grid] = window, clip_mask
    clip_mask_xray = xarray.DataArray(
        clip_mask,
        dims=(cropped_ds.rio.y_dim, cropped_ds.rio.x_dim),
    )
    dst_nodata = xds.rio._get_dst_nodata(None)
    cropped_ds = cropped_ds.where(clip_mask_xray, other=dst_nodata)
    if dst_nodata is not None and xds.rio.encoded_nodata is None:
        # only write nodata if it is not already encoded
        cropped_ds = cropped_ds.rio.write_nodata(dst_nodata, inplace=True)
        if xds.rio.nodata is None:
            warnings.warn(
                f"Nodata value not found. Using default nodata value: {dst_nodata}.{_get_data_var_message(xds)}"
            )
    if drop:
        # clip to the valid data region
        cropped_ds.rio.set_spatial_dims(
            x_dim=xds.rio.x_dim, y_dim=xds.rio.y_dim, inplace=True
        )
        cropped_ds = _clip_to_data(dataset=cropped_ds, clip_mask=clip_mask)
    return cropped_ds
