import json
import os
from contextlib import nullcontext
from functools import partial

import numpy
import pytest
import rasterio
import xarray
from affine import Affine
from numpy.testing import assert_almost_equal, assert_array_equal

import rioxarray
from rioxarray.exceptions import (
    MissingCRS,
    MissingSpatialDimensionError,
    NoDataInBounds,
    OneDimensionalRaster,
    RioXarrayError,
)
from test.conftest import (
    TEST_COMPARE_DATA_DIR,
    TEST_INPUT_DATA_DIR,
    _assert_xarrays_equal,
    open_rasterio_engine,
)


def test_slice_xy(modis_clip):
    if isinstance(modis_clip["open"], partial):
        # SKIP: parse_coodinates=False is not supported
        return
    with (
        modis_clip["open"](modis_clip["input"]) as xdi,
        modis_clip["open"](modis_clip["compare"]) as xdc,
    ):
        clipped_ds = xdi.rio.slice_xy(
            minx=-7272967.195874103,  # xdi.x[4].values,
            miny=5048602.8438240355,  # xdi.y[6].values,
            maxx=-7272503.8831575755,  # xdi.x[6].values,
            maxy=5049297.812898826,  # xdi.y[4].values - resolution_y,
        )
        assert xdi.rio._cached_transform() != clipped_ds.rio._cached_transform()
        var = "__xarray_dataarray_variable__"
        try:
            clipped_ds_values = clipped_ds[var].values
        except KeyError:
            clipped_ds_values = clipped_ds.values
        try:
            xdc_values = xdc[var].values
        except KeyError:
            xdc_values = xdc.values
        assert_almost_equal(clipped_ds_values, xdc_values)
        assert_almost_equal(
            tuple(clipped_ds.rio.transform()), tuple(xdc.rio.transform())
        )
        # make sure it safely writes to netcdf
        clipped_ds.to_netcdf(modis_clip["output"])


def test_clip_box(modis_clip):
    with (
        modis_clip["open"](modis_clip["input"]) as xdi,
        modis_clip["open"](modis_clip["compare"]) as xdc,
    ):
        clipped_ds = xdi.rio.clip_box(
            minx=-7272967.195874103,  # xdi.x[4].values,
            miny=5048602.8438240355,  # xdi.y[6].values,
            maxx=-7272503.8831575755,  # xdi.x[6].values,
            maxy=5049066.156540562,  # xdi.y[4].values,
        )
        assert xdi.rio._cached_transform() != clipped_ds.rio._cached_transform()
        var = "__xarray_dataarray_variable__"
        try:
            clipped_ds_values = clipped_ds[var].values
        except KeyError:
            clipped_ds_values = clipped_ds.values
        try:
            xdc_values = xdc[var].values
        except KeyError:
            xdc_values = xdc.values
        assert_almost_equal(clipped_ds_values, xdc_values)
        assert_almost_equal(
            tuple(clipped_ds.rio.transform()), tuple(xdc.rio.transform())
        )
        # make sure it safely writes to netcdf
        clipped_ds.to_netcdf(modis_clip["output"])


def test_clip_box__auto_expand(modis_clip):
    with (
        modis_clip["open"](modis_clip["input"]) as xdi,
        modis_clip["open"](modis_clip["compare_expand"]) as xdc,
    ):
        clipped_ds = xdi.rio.clip_box(
            minx=-7272735.53951584,  # xdi.x[5].values
            miny=5048834.500182299,  # xdi.y[5].values
            maxx=-7272735.53951584,  # xdi.x[5].values
            maxy=5048834.500182299,  # xdi.y[5].values
            auto_expand=True,
        )
        assert xdi.rio._cached_transform() != clipped_ds.rio._cached_transform()
        var = "__xarray_dataarray_variable__"
        try:
            clipped_ds_values = clipped_ds[var].values
        except KeyError:
            clipped_ds_values = clipped_ds.values
        try:
            xdc_values = xdc[var].values
        except KeyError:
            xdc_values = xdc.values
        assert_almost_equal(clipped_ds_values, xdc_values)
        assert_almost_equal(
            tuple(clipped_ds.rio.transform()), tuple(xdc.rio.transform())
        )
        # make sure it safely writes to netcdf
        clipped_ds.to_netcdf(modis_clip["output"])


def test_clip_box__nodata_error(modis_clip):
    with modis_clip["open"](modis_clip["input"]) as xdi:
        with pytest.raises(
            rasterio.errors.WindowError, match="Bounds and transform are inconsistent"
        ):
            xdi.rio.clip_box(
                minx=-8272735.53951584,  # xdi.x[5].values
                miny=8048371.187465771,  # xdi.y[7].values
                maxx=-8272967.195874103,  # xdi.x[4].values
                maxy=8048834.500182299,  # xdi.y[5].values
            )


def test_clip_box__one_dimension_error(modis_clip):
    with modis_clip["open"](modis_clip["input"]) as xdi:
        var_match = ""
        if hasattr(xdi, "name") and xdi.name:
            var_match = " Data variable: __xarray_dataarray_variable__"
        # test exception after raster clipped
        with pytest.raises(
            OneDimensionalRaster,
            match=(
                "At least one of the clipped raster x,y coordinates has "
                f"only one point.{var_match}"
            ),
        ):
            xdi.rio.clip_box(
                minx=-7272735.53951584,  # xdi.x[5].values
                miny=5048834.500182299,  # xdi.y[5].values
                maxx=-7272735.53951584,  # xdi.x[5].values
                maxy=5048834.500182299,  # xdi.y[5].values
            )
        # test exception before raster clipped
        with pytest.raises(OneDimensionalRaster):
            xdi.isel(x=slice(5, 6), y=slice(5, 6)).rio.clip_box(
                minx=-7272735.53951584,  # xdi.x[5].values
                miny=5048371.187465771,  # xdi.y[7].values
                maxx=-7272272.226799311,  # xdi.x[7].values
                maxy=5048834.500182299,  # xdi.y[5].values
            )


def test_clip_box__one_dimension_error__allowed(modis_clip):
    with modis_clip["open"](modis_clip["input"]) as xdi:
        # test after raster clipped
        assert xdi.rio.clip_box(
            minx=-7272735.53951584,  # xdi.x[5].values
            miny=5048834.500182299,  # xdi.y[5].values
            maxx=-7272735.53951584,  # xdi.x[5].values
            maxy=5048834.500182299,  # xdi.y[5].values
            allow_one_dimensional_raster=True,
        ).rio.shape == (1, 1)
        # test before raster clipped
        if not isinstance(modis_clip["open"], partial):
            assert xdi.isel(x=slice(5, 6), y=slice(5, 6)).rio.clip_box(
                minx=-7272735.53951584,  # xdi.x[5].values
                miny=5048371.187465771,  # xdi.y[7].values
                maxx=-7272272.226799311,  # xdi.x[7].values
                maxy=5048834.500182299,  # xdi.y[5].values
                allow_one_dimensional_raster=True,
            ).rio.shape == (1, 1)


def test_clip_box__nodata_in_bounds():
    with rioxarray.open_rasterio(
        os.path.join(TEST_INPUT_DATA_DIR, "clip_bbox__out_of_bounds.tif")
    ) as xds:
        with pytest.raises(NoDataInBounds):
            xds.rio.clip_box(
                135.7821043660001123,
                -17.1608065079999506,
                135.7849362810001139,
                -17.1580839999999739,
                crs="EPSG:4326",
            )

        with pytest.raises(NoDataInBounds):
            xds.rio.reproject("EPSG:4326").rio.clip_box(
                135.7821043660001123,
                -17.1608065079999506,
                135.7849362810001139,
                -17.1580839999999739,
            )


def test_clip_box__reproject_bounds(modis_clip):
    with modis_clip["open"](modis_clip["input"]) as xdi:
        clipped = xdi.rio.clip_box(
            minx=-93.1558,
            miny=45.403,
            maxx=-93.1557,
            maxy=45.4065,
            crs="EPSG:4326",
        )
        assert_almost_equal(
            clipped.rio.bounds(),
            (
                -7272851.367694971,
                5048487.015644904,
                -7272156.398620179,
                5049181.9847196955,
            ),
        )


def test_clip_box__antimeridian():
    xds = xarray.DataArray(
        numpy.zeros((5, 5)),
        dims=("y", "x"),
        coords={"x": range(-180, 180, 72), "y": range(-90, 90, 36)},
    )
    xds.rio.write_crs("EPSG:4326", inplace=True)
    with pytest.raises(RioXarrayError, match="antimeridian"):
        xds.rio.clip_box(
            minx=1722483.900174921,
            miny=5228058.6143420935,
            maxx=4624385.494808555,
            maxy=8692574.544944234,
            crs="EPSG:3851",
        )


def test_clip_box__mising_crs():
    xds = xarray.DataArray(
        numpy.zeros((5, 5)),
        dims=("y", "x"),
        coords={"x": range(-180, 180, 72), "y": range(-90, 90, 36)},
    )
    with pytest.raises(MissingCRS):
        xds.rio.clip_box(
            minx=1722483.900174921,
            miny=5228058.6143420935,
            maxx=4624385.494808555,
            maxy=8692574.544944234,
            crs="EPSG:3851",
        )


@pytest.mark.parametrize("from_disk", [True, False])
@pytest.mark.parametrize(
    "open_func",
    [
        rioxarray.open_rasterio,
        partial(rioxarray.open_rasterio, parse_coordinates=False),
        partial(rioxarray.open_rasterio, parse_coordinates=False, masked=True),
        open_rasterio_engine,
        partial(open_rasterio_engine, parse_coordinates=False),
        partial(open_rasterio_engine, parse_coordinates=False, mask_and_scale=False),
    ],
)
def test_clip_geojson(open_func, from_disk):
    with open_func(
        os.path.join(TEST_COMPARE_DATA_DIR, "small_dem_3m_merged.tif"),
    ) as xdi:
        # get subset for testing
        subset = xdi.isel(x=slice(150, 160), y=slice(100, 150))
        comp_subset = subset.isel(x=slice(1, None), y=slice(1, None))
        if isinstance(comp_subset, xarray.Dataset):
            comp_subset = comp_subset.band_data
        # add transform for test
        comp_subset.rio.write_transform(inplace=True)
        # add grid mapping for test
        comp_subset.rio.write_crs(subset.rio.crs, inplace=True)
        if comp_subset.rio.encoded_nodata is None:
            comp_subset.rio.write_nodata(comp_subset.rio.nodata, inplace=True)

        geometries = [
            {
                "type": "Polygon",
                "coordinates": [
                    [
                        [425499.18381405267, 4615331.540546387],
                        [425499.18381405267, 4615478.540546387],
                        [425526.18381405267, 4615478.540546387],
                        [425526.18381405267, 4615331.540546387],
                        [425499.18381405267, 4615331.540546387],
                    ]
                ],
            }
        ]
        # test data array
        clipped = xdi.rio.clip(geometries, from_disk=from_disk)
        if isinstance(clipped, xarray.Dataset):
            clipped = clipped.band_data
        _assert_xarrays_equal(clipped, comp_subset)

        # test dataset
        if isinstance(xdi, xarray.DataArray):
            clipped_ds = xdi.to_dataset(name="band_data").rio.clip(geometries)
        else:
            clipped_ds = xdi.rio.clip(geometries)
        comp_subset_ds = comp_subset.to_dataset(name="band_data")
        # This coordinate checking is skipped when parse_coordinates=False
        # as the auto-generated coordinates differ and can be ignored
        _assert_xarrays_equal(
            clipped_ds, comp_subset_ds, skip_xy_check=isinstance(open_func, partial)
        )
        # check the transform
        assert_almost_equal(
            tuple(clipped_ds.rio.transform()),
            (3.0, 0.0, 425500.68381405267, 0.0, -3.0, 4615477.040546387, 0.0, 0.0, 1.0),
        )


@pytest.mark.parametrize(
    "invert, from_disk, expected_sum",
    [
        (False, False, 2150837592),
        (True, False, 535691205),
        (False, True, 2150837592),
        (True, True, 535691205),
    ],
)
@pytest.mark.parametrize(
    "open_func",
    [
        rioxarray.open_rasterio,
        partial(rioxarray.open_rasterio, parse_coordinates=False),
    ],
)
def test_clip_geojson__no_drop(open_func, invert, from_disk, expected_sum):
    with open_func(
        os.path.join(TEST_COMPARE_DATA_DIR, "small_dem_3m_merged.tif")
    ) as xdi:
        geometries = [
            {
                "type": "Polygon",
                "coordinates": [
                    [
                        [-93.880889448126, 41.68465068553298],
                        [-93.89966980835203, 41.68465068553298],
                        [-93.89966980835203, 41.689430423525266],
                        [-93.880889448126, 41.689430423525266],
                        [-93.880889448126, 41.68465068553298],
                    ]
                ],
            }
        ]
        # test data array
        clipped = xdi.rio.clip(
            geometries, "epsg:4326", drop=False, invert=invert, from_disk=from_disk
        )
        assert clipped.rio.crs == xdi.rio.crs
        assert clipped.shape == xdi.shape
        assert clipped.sum().item() == expected_sum
        assert clipped.rio.nodata == 0.0
        assert clipped.rio.nodata == xdi.rio.nodata

        # test dataset
        clipped_ds = xdi.to_dataset(name="test_data").rio.clip(
            geometries, "epsg:4326", drop=False, invert=invert
        )
        assert clipped_ds.rio.crs == xdi.rio.crs
        assert clipped_ds.test_data.shape == xdi.shape
        assert clipped_ds.test_data.sum().item() == expected_sum
        assert clipped_ds.test_data.rio.nodata == xdi.rio.nodata


@pytest.mark.parametrize("from_disk", [True, False])
@pytest.mark.parametrize(
    "dtype, file_nodata, fill_value",
    [
        ("int16", None, -32768),
        ("int16", -1, -1),
        ("uint16", None, 65535),
        ("uint16", 0, 0),
        ("int64", None, -9223372036854775808),
        ("int64", 0, 0),
        ("uint64", None, 18446744073709551615),
        ("uint64", 0, 0),
    ],
)
def test_clip__integer__from_file(dtype, file_nodata, fill_value, from_disk, tmp_path):
    input_raster = tmp_path / "input.tif"
    values = [2, 7]
    with rasterio.open(
        input_raster,
        "w",
        driver="GTiff",
        height=1,
        width=3,
        count=1,
        crs="EPSG:32615",
        transform=Affine(3.0, 0.0, 425500.0, 0.0, -3.0, 4615477.0),
        dtype=dtype,
        nodata=file_nodata,
    ) as rds:
        rds.write(numpy.array([[[*values, 3]]], dtype=dtype))

    # covers the first 2 pixels
    geometries = [
        {
            "type": "Polygon",
            "coordinates": [
                [
                    [425500.0, 4615474.0],
                    [425500.0, 4615477.0],
                    [425506.0, 4615477.0],
                    [425506.0, 4615474.0],
                    [425500.0, 4615474.0],
                ]
            ],
        }
    ]
    with (
        rioxarray.open_rasterio(input_raster) as xds,
        (
            pytest.warns(UserWarning, match="Using default nodata value")
            if file_nodata is None
            else nullcontext()
        ),
    ):
        clipped = xds.rio.clip(geometries, drop=False, from_disk=from_disk)

    assert clipped.dtype == dtype
    assert clipped.rio.nodata == fill_value
    assert clipped.values.tolist() == [[[*values, clipped.rio.nodata]]]


@pytest.mark.parametrize("drop", [True, False])
@pytest.mark.parametrize(
    "dtype, file_nodata, open_kwargs, expected",
    [
        ("int16", None, {}, [1, 2, -32768, -32768]),
        ("float32", None, {}, [1, 2, numpy.nan, numpy.nan]),
        ("int16", None, {"masked": True}, [1, 2, numpy.nan, numpy.nan]),
        ("int16", 2, {}, [1, 2, 2, 2]),
        ("int16", 2, {"masked": True}, [1, numpy.nan, numpy.nan, numpy.nan]),
        ("int16", None, {"mask_and_scale": True}, [10.5, 11, numpy.nan, numpy.nan]),
        (
            "int16",
            2,
            {"mask_and_scale": True},
            [10.5, numpy.nan, numpy.nan, numpy.nan],
        ),
    ],
)
def test_clip__from_disk__mask_and_scale(
    dtype, file_nodata, open_kwargs, expected, drop, tmp_path
):
    input_raster = tmp_path / "input.tif"
    with rasterio.open(
        input_raster,
        "w",
        driver="GTiff",
        height=2,
        width=4,
        count=1,
        crs="EPSG:32615",
        transform=Affine(3.0, 0.0, 425500.0, 0.0, -3.0, 4615477.0),
        dtype=dtype,
        nodata=file_nodata,
    ) as rds:
        rds.write(numpy.array([[[1, 2, 3, 4], [1, 2, 3, 4]]], dtype=dtype))
        rds.scales = (0.5,)
        rds.offsets = (10.0,)

    # covers the first 2 columns, the bounds are in the third column
    geometries = [
        {
            "type": "Polygon",
            "coordinates": [
                [
                    [425500.0, 4615471.0],
                    [425500.0, 4615477.0],
                    [425507.0, 4615477.0],
                    [425507.0, 4615471.0],
                    [425500.0, 4615471.0],
                ]
            ],
        }
    ]
    with rioxarray.open_rasterio(input_raster, **open_kwargs) as xds:
        clipped = xds.rio.clip(geometries, drop=drop, from_disk=True)
        in_memory = xds.rio.clip(geometries, drop=drop)

    expected = expected[:2] if drop else expected
    assert_array_equal(clipped.values, [[expected, expected]])
    assert clipped.dtype.kind == in_memory.dtype.kind
    assert_array_equal(clipped.rio.nodata, in_memory.rio.nodata)
    if file_nodata is not None:
        assert clipped.encoding == in_memory.encoding
    if set(open_kwargs) & {"mask_and_scale", "masked"}:
        assert clipped.rio.encoded_nodata is not None
        assert numpy.isnan(clipped.rio.nodata)


def test_clip__from_disk__warped_vrt():
    with (
        rasterio.open(
            os.path.join(TEST_COMPARE_DATA_DIR, "small_dem_3m_merged.tif")
        ) as src,
        rasterio.vrt.WarpedVRT(src, crs="EPSG:4326") as vrt,
        rioxarray.open_rasterio(vrt) as xds,
    ):
        left, bottom, right, top = xds.isel(
            x=slice(10, 15), y=slice(5, 10)
        ).rio.bounds()
        geometries = [
            {
                "type": "Polygon",
                "coordinates": [
                    [
                        [left, bottom],
                        [left, top],
                        [right, top],
                        [right, bottom],
                        [left, bottom],
                    ]
                ],
            }
        ]
        clipped = xds.rio.clip(geometries, from_disk=True)
        assert_almost_equal(clipped.rio.bounds(), (left, bottom, right, top), decimal=4)
        assert clipped.rio.crs == xds.rio.crs


def test_clip__invert_drop():
    xda = (
        xarray.DataArray(
            numpy.arange(100, dtype="int16").reshape(10, 10),
            dims=("y", "x"),
            coords={"y": numpy.arange(9.5, 0, -1), "x": numpy.arange(0.5, 10)},
        )
        .rio.write_crs("EPSG:32615")
        .rio.write_nodata(-1)
    )

    square = {
        "type": "Polygon",
        "coordinates": [[(4, 4), (6, 4), (6, 6), (4, 6), (4, 4)]],
    }
    clipped = xda.rio.clip([square], invert=True, drop=True)
    assert clipped.shape == (10, 10)
    assert (clipped != -1).sum() == 96


def test_clip__nodata_in_bounds():
    xda = (
        xarray.DataArray(
            numpy.arange(100, dtype="int16").reshape(10, 10),
            dims=("y", "x"),
            coords={"y": numpy.arange(9.5, 0, -1), "x": numpy.arange(0.5, 10)},
        )
        .rio.write_crs("EPSG:32615")
        .rio.write_nodata(-1)
    )
    outside = {
        "type": "Polygon",
        "coordinates": [[(20, 20), (22, 20), (22, 22), (20, 22), (20, 20)]],
    }
    with pytest.raises(NoDataInBounds):
        xda.rio.clip([outside])


def test_clip__non_geospatial(dummy_dataset_non_geospatial):
    # check for variables without spatial dims
    geometries = [
        {
            "type": "Polygon",
            "coordinates": [
                [
                    [425499.18381405267, 4615331.540546387],
                    [425499.18381405267, 4615478.540546387],
                    [425526.18381405267, 4615478.540546387],
                    [425526.18381405267, 4615331.540546387],
                    [425499.18381405267, 4615331.540546387],
                ]
            ],
        }
    ]
    ds = dummy_dataset_non_geospatial
    assert ds.stuff.shape == (6, 6, 6)
    with pytest.raises(MissingSpatialDimensionError):
        ds.rio.clip(geometries)

    ds_clip = ds[["stuff", "meta"]].rio.clip(geometries)
    assert ds_clip.stuff.shape == (6, 4, 4)
    assert "meta" in ds_clip.data_vars

    with rioxarray.set_options(skip_missing_spatial_dims=True):
        ds_clip = ds.rio.clip(geometries)
        assert ds_clip.stuff.shape == (6, 4, 4)
        assert "meta" in ds_clip.data_vars
        assert "non_geo_stuff" in ds_clip.data_vars


def test_clip_box__non_geospatial(dummy_dataset_non_geospatial):
    ds = dummy_dataset_non_geospatial
    assert ds.stuff.shape == (6, 6, 6)
    with pytest.raises(MissingSpatialDimensionError):
        ds.rio.clip_box(
            minx=425500.18381405,
            miny=4615395.54054639,
            maxx=425520.18381405,
            maxy=4615414.54054639,
        )

    ds_clip_box = ds[["stuff", "meta"]].rio.clip_box(
        minx=425500.18381405,
        miny=4615395.54054639,
        maxx=425520.18381405,
        maxy=4615414.54054639,
    )
    assert ds_clip_box.stuff.shape == (6, 2, 3)
    assert "meta" in ds_clip_box.data_vars

    with rioxarray.set_options(skip_missing_spatial_dims=True):
        ds_clip_box = ds.rio.clip_box(
            minx=425500.18381405,
            miny=4615395.54054639,
            maxx=425520.18381405,
            maxy=4615414.54054639,
        )
        assert ds_clip_box.stuff.shape == (6, 2, 3)
        assert "meta" in ds_clip_box.data_vars
        assert "non_geo_stuff" in ds_clip_box.data_vars


def test_clip_missing_crs():
    test_da = xarray.DataArray(
        numpy.zeros((5, 5)),
        dims=("y", "x"),
        coords={"y": numpy.arange(1, 6), "x": numpy.arange(2, 7)},
    )
    with pytest.raises(MissingCRS):
        test_da.rio.clip({}, 4326)


def test_clip_nonstandard_dims__dataset():
    with open(os.path.join(TEST_INPUT_DATA_DIR, "nonstandard_dim_geom.json")) as ndj:
        geom = json.load(ndj)
    with xarray.open_dataset(
        os.path.join(TEST_INPUT_DATA_DIR, "nonstandard_dim.nc")
    ) as xds:
        xds.coords["lon"].attrs = {}
        xds.coords["lat"].attrs = {}
        clipped = xds.rio.set_spatial_dims(x_dim="lon", y_dim="lat").rio.clip([geom])
        assert clipped.rio.width == 6
        assert clipped.rio.height == 5


def test_clip_nonstandard_dims__array():
    with open(os.path.join(TEST_INPUT_DATA_DIR, "nonstandard_dim_geom.json")) as ndj:
        geom = json.load(ndj)
    with xarray.open_dataset(
        os.path.join(TEST_INPUT_DATA_DIR, "nonstandard_dim.nc")
    ) as xds:
        xds.coords["lon"].attrs = {}
        xds.coords["lat"].attrs = {}
        clipped = xds.analysed_sst.rio.set_spatial_dims(
            x_dim="lon", y_dim="lat"
        ).rio.clip([geom])
        assert clipped.rio.width == 6
        assert clipped.rio.height == 5


def test_clip_box_nonstandard_dims__dataset():
    with xarray.open_dataset(
        os.path.join(TEST_INPUT_DATA_DIR, "nonstandard_dim.nc")
    ) as xds:
        xds.coords["lon"].attrs = {}
        xds.coords["lat"].attrs = {}
        clipped = xds.rio.set_spatial_dims(x_dim="lon", y_dim="lat").rio.clip_box(
            -70.51367964678269,
            -23.780199727400767,
            -70.44589567737998,
            -23.71896017814794,
        )
        assert clipped.rio.width == 7
        assert clipped.rio.height == 7


def test_clip_box_nonstandard_dims__array():
    with xarray.open_dataset(
        os.path.join(TEST_INPUT_DATA_DIR, "nonstandard_dim.nc")
    ) as xds:
        xds.coords["lon"].attrs = {}
        xds.coords["lat"].attrs = {}
        clipped = xds.analysed_sst.rio.set_spatial_dims(
            x_dim="lon", y_dim="lat"
        ).rio.clip_box(
            -70.51367964678269,
            -23.780199727400767,
            -70.44589567737998,
            -23.71896017814794,
        )
        assert clipped.rio.width == 7
        assert clipped.rio.height == 7


def test_slice_xy_nonstandard_dims__array():
    with xarray.open_dataset(
        os.path.join(TEST_INPUT_DATA_DIR, "nonstandard_dim.nc")
    ) as xds:
        xds.coords["lon"].attrs = {}
        xds.coords["lat"].attrs = {}
        clipped = xds.analysed_sst.rio.set_spatial_dims(
            x_dim="lon", y_dim="lat"
        ).rio.slice_xy(
            -70.51367964678269,
            -23.780199727400767,
            -70.44589567737998,
            -23.71896017814794,
        )
        assert clipped.rio.width == 7
        assert clipped.rio.height == 7
