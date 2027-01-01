from unittest.mock import patch

import numpy
import pytest
import xarray
from affine import Affine
from numpy.testing import assert_almost_equal
from rasterio.crs import CRS
from rasterio.features import geometry_mask

from rioxarray import set_options
from rioxarray.enum import Convention
from rioxarray.exceptions import OneDimensionalRaster


def test_reproject_cf_to_zarr_conventions():
    data = xarray.DataArray(
        numpy.random.rand(10, 10),
        dims=["y", "x"],
        coords={"y": numpy.arange(10), "x": numpy.arange(10)},
    )
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
    data.rio.write_transform(transform, inplace=True, convention=Convention.CF)
    data.rio.write_crs(CRS.from_epsg(4326), inplace=True, convention=Convention.CF)
    assert sorted(data.coords) == ["spatial_ref", "x", "y"]
    assert "grid_mapping" in data.encoding
    with set_options(convention=Convention.ZARR):
        out = data.rio.reproject("EPSG:6933")
        assert out.rio.crs == CRS.from_epsg(6933)
        assert sorted(out.coords) == ["x", "y"]
        assert "grid_mapping" not in out.encoding
        assert {
            "proj:wkt2",
            "spatial:bbox",
            "spatial:dimensions",
            "spatial:registration",
            "spatial:shape",
            "spatial:transform",
            "zarr_conventions",
        } & set(out.attrs)


def test_reproject_zarr_to_cf_conventions():
    data = xarray.DataArray(
        numpy.random.rand(10, 10),
        dims=["y", "x"],
        coords={"y": numpy.arange(10), "x": numpy.arange(10)},
    )
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
    data.rio.write_transform(transform, inplace=True, convention=Convention.ZARR)
    data.rio.write_crs(CRS.from_epsg(4326), inplace=True, convention=Convention.ZARR)
    assert sorted(data.coords) == ["x", "y"]
    assert {
        "proj:wkt2",
        "spatial:bbox",
        "spatial:dimensions",
        "spatial:registration",
        "spatial:shape",
        "spatial:transform",
        "zarr_conventions",
    } & set(data.attrs)
    with set_options(convention=Convention.CF):
        out = data.rio.reproject("EPSG:6933")
        assert out.rio.crs == CRS.from_epsg(6933)
        assert sorted(out.coords) == ["spatial_ref", "x", "y"]
        assert sorted(out.encoding) == ["grid_mapping"]
        assert sorted(out.attrs) == ["_FillValue"]


def test_clip_cf_to_zarr_conventions():
    data = xarray.DataArray(
        numpy.random.rand(10, 10),
        dims=["y", "x"],
        coords={"y": numpy.arange(10), "x": numpy.arange(10)},
    )
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
    data.rio.write_nodata(-1, inplace=True)
    data.rio.write_transform(transform, inplace=True, convention=Convention.CF)
    data.rio.write_crs(CRS.from_epsg(4326), inplace=True, convention=Convention.CF)
    assert sorted(data.coords) == ["spatial_ref", "x", "y"]
    assert "grid_mapping" in data.encoding
    geom = {
        "type": "Polygon",
        "coordinates": [[[5.0, 0.0], [5.0, 5.0], [0.0, 5.0], [0.0, 0.0], [5.0, 0.0]]],
    }
    with set_options(convention=Convention.ZARR):
        out = data.rio.clip([geom], crs="EPSG:4326")
        assert out.rio.crs == CRS.from_epsg(4326)
        assert sorted(out.coords) == ["x", "y"]
        assert out.encoding == {}
        assert {
            "proj:wkt2",
            "spatial:bbox",
            "spatial:dimensions",
            "spatial:registration",
            "spatial:shape",
            "spatial:transform",
            "zarr_conventions",
        } & set(out.attrs)


def test_clip_zarr_to_cf_conventions():
    data = xarray.DataArray(
        numpy.random.rand(10, 10),
        dims=["y", "x"],
        coords={"y": numpy.arange(10), "x": numpy.arange(10)},
    )
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
    data.rio.write_nodata(-1, inplace=True)
    data.rio.write_transform(transform, inplace=True, convention=Convention.ZARR)
    data.rio.write_crs(CRS.from_epsg(4326), inplace=True, convention=Convention.ZARR)
    assert sorted(data.coords) == ["x", "y"]
    assert {
        "proj:wkt2",
        "spatial:bbox",
        "spatial:dimensions",
        "spatial:registration",
        "spatial:shape",
        "spatial:transform",
        "zarr_conventions",
    } & set(data.attrs)
    geom = {
        "type": "Polygon",
        "coordinates": [[[5.0, 0.0], [5.0, 5.0], [0.0, 5.0], [0.0, 0.0], [5.0, 0.0]]],
    }
    with set_options(convention=Convention.CF):
        out = data.rio.clip([geom], crs="EPSG:4326")
        assert out.rio.crs == CRS.from_epsg(4326)
        assert sorted(out.coords) == ["spatial_ref", "x", "y"]
        assert sorted(out.encoding) == ["grid_mapping"]
        assert sorted(out.attrs) == ["_FillValue"]


def test_write_crs_preserves_transform_cf():
    transform = Affine.translation(12, 56) @ Affine.scale(0.5, -0.5)
    data = xarray.DataArray(numpy.zeros((20, 30)), dims=("y", "x"))
    data.rio.write_transform(transform, inplace=True, convention=Convention.CF)

    result = data.rio.write_crs("EPSG:4326", inplace=True, convention=Convention.CF)
    assert_almost_equal(tuple(result.rio.transform()), tuple(transform))
    assert_almost_equal(tuple(data.rio.transform()), tuple(transform))


@pytest.mark.parametrize(
    "dtype, expected_nodata",
    [("uint8", 255), ("uint16", 65535), ("int16", -32768), ("int32", -2147483648)],
)
def test_clip__integer_without_nodata(dtype, expected_nodata):
    xds = xarray.DataArray(
        numpy.array(
            [
                [1, 2],
                [3, 4],
            ],
            dtype=dtype,
        ),
        dims=("y", "x"),
        coords={"x": [1, 2], "y": [1, 2]},
    ).rio.write_crs("EPSG:4326")
    geometries = [
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [0, 2], [2, 2], [2, 0], [0, 0]]],
        }
    ]
    with pytest.warns(UserWarning, match="Using default nodata value"):
        clipped = xds.rio.clip(geometries, drop=False)
    assert clipped.dtype == dtype
    assert clipped.rio.nodata == expected_nodata
    expected = numpy.full((2, 2), expected_nodata, dtype=dtype)
    expected[0, :] = [1, 2]
    numpy.testing.assert_array_equal(clipped.values, expected)


@pytest.mark.parametrize("drop", [True, False])
def test_dataset_clip_reuses_mask_on_same_grid(drop):
    data = xarray.DataArray(
        numpy.arange(9).reshape(3, 3),
        dims=("y", "x"),
        coords={"x": [0.5, 1.5, 2.5], "y": [2.5, 1.5, 0.5]},
    )
    dataset = xarray.Dataset(
        {"a": data.rio.write_nodata(-1), "b": (data + 10).rio.write_nodata(-2)}
    ).rio.write_crs(4326)
    geometries = [
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [2, 0], [0, 2], [0, 0]]],
        }
    ]
    with patch("rioxarray._spatial_utils.geometry_mask", wraps=geometry_mask) as mask:
        clipped = dataset.rio.clip(geometries, drop=drop)
        mask.assert_called_once()

    for var in dataset.data_vars:
        xarray.testing.assert_identical(
            clipped[var], dataset[var].rio.clip(geometries, drop=drop)
        )


def test_dataset_clip_same_dimensions_different_transforms():
    data = xarray.DataArray(numpy.arange(9).reshape(3, 3), dims=("y", "x"))
    data = data.rio.write_nodata(-1).rio.write_crs(4326, convention=Convention.ZARR)
    dataset = xarray.Dataset(
        {
            name: data.rio.write_transform(
                Affine.translation(left, 3) @ Affine.scale(1, -1),
                convention=Convention.ZARR,
            )
            for name, left in [("a", 0), ("b", 1)]
        }
    )
    geometries = [
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]],
        }
    ]
    clipped = dataset.rio.clip(geometries, drop=False)
    for var in dataset.data_vars:
        xarray.testing.assert_equal(
            clipped[var], dataset[var].rio.clip(geometries, drop=False)
        )


def test_clip_box_auto_expand_allows_single_column():
    data = xarray.DataArray(
        [[1, 2], [3, 4]],
        dims=["y", "x"],
        coords={"y": [1.5, 0.5], "x": [0.5, 1.5]},
    )
    data.rio.write_crs(4326, inplace=True)
    # The box is just west of the raster. Expanding it reaches only the first column.
    bounds = (-1, 0, -0.25, 2)
    with pytest.raises(OneDimensionalRaster):
        data.rio.clip_box(*bounds, auto_expand=True)

    clipped = data.rio.clip_box(
        *bounds, auto_expand=True, allow_one_dimensional_raster=True
    )
    xarray.testing.assert_equal(clipped, data.isel(x=slice(0, 1)))
