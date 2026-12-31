"""Unit tests for the Zarr convention module."""

import numpy as np
import pytest
import xarray as xr
from affine import Affine
from rasterio.crs import CRS

import rioxarray  # noqa: F401
from rioxarray._convention import zarr
from rioxarray._convention.zarr import ZarrConvention


def test_has_convention_declared__proj():
    """Test checking for proj: convention declaration."""
    attrs = {
        "zarr_conventions": [
            {
                "name": "proj",
                "uuid": "f17cb550-5864-4468-aeb7-f3180cfb622f",
            }
        ]
    }
    assert zarr.has_convention_declared(attrs, "proj") is True
    assert zarr.has_convention_declared(attrs, "spatial") is False


def test_has_convention_declared__spatial():
    """Test checking for spatial: convention declaration."""
    attrs = {
        "zarr_conventions": [
            {
                "name": "spatial",
                "uuid": "689b58e2-cf7b-45e0-9fff-9cfc0883d6b4",
            }
        ]
    }
    assert zarr.has_convention_declared(attrs, "spatial") is True
    assert zarr.has_convention_declared(attrs, "proj") is False


@pytest.mark.parametrize("name", ["proj", "proj:", None])
def test_has_convention_declared__uuid(name):
    """The uuid identifies the convention, whatever the name is."""
    convention = {"uuid": "f17cb550-5864-4468-aeb7-f3180cfb622f"}
    if name is not None:
        convention["name"] = name
    attrs = {"zarr_conventions": [convention]}
    assert zarr.has_convention_declared(attrs, "proj") is True
    assert zarr.has_convention_declared(attrs, "spatial") is False


def test_has_convention_declared__not_declared():
    """Test when no convention is declared."""
    attrs = {}
    assert zarr.has_convention_declared(attrs, "proj") is False
    assert zarr.has_convention_declared(attrs, "spatial") is False


def test_get_declared_conventions():
    """Test getting all declared conventions."""
    attrs = {
        "zarr_conventions": [
            {"name": "proj", "uuid": "test-uuid-1"},
            {"name": "spatial", "uuid": "test-uuid-2"},
        ]
    }
    declared = zarr.get_declared_conventions(attrs)
    assert declared == {"proj", "spatial"}


def test_parse_spatial_transform():
    """Test parsing spatial:transform array."""
    transform_array = [1.0, 0.0, 100.0, 0.0, -1.0, 200.0]
    result = zarr.parse_spatial_transform(transform_array)
    assert result == Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0)


@pytest.mark.parametrize(
    "registration, expected",
    [
        (None, Affine(10.0, 2.0, 500000.0, 3.0, -10.0, 4500000.0)),
        ("pixel", Affine(10.0, 2.0, 500000.0, 3.0, -10.0, 4500000.0)),
        # matches GDAL reading the same tiepoint from a PixelIsPoint GeoTIFF
        ("node", Affine(10.0, 2.0, 499994.0, 3.0, -10.0, 4500003.5)),
    ],
)
def test_read_transform__registration(registration, expected):
    """Test that a node-registered transform is read as pixel corners."""
    data = xr.DataArray(np.zeros((10, 20)), dims=["y", "x"])
    data.attrs["zarr_conventions"] = [zarr.SPATIAL_CONVENTION]
    data.attrs["spatial:transform"] = [10.0, 2.0, 500000.0, 3.0, -10.0, 4500000.0]
    if registration is not None:
        data.attrs["spatial:registration"] = registration
    assert ZarrConvention.read_transform(data).almost_equals(expected)
    assert data.rio.transform().almost_equals(expected)


def test_read_transform__node_registration_bounds():
    """Test that node-registered cells extend half a cell past the transform."""
    data = xr.DataArray(np.zeros((181, 361)), dims=["y", "x"])
    data.attrs["zarr_conventions"] = [zarr.SPATIAL_CONVENTION]
    data.attrs["spatial:transform"] = [1.0, 0.0, -180.0, 0.0, -1.0, 90.0]
    data.attrs["spatial:registration"] = "node"
    assert data.rio.bounds() == (-180.5, -90.5, 180.5, 90.5)


def test_parse_spatial_transform__invalid():
    """Test parsing invalid spatial:transform."""
    assert zarr.parse_spatial_transform([1, 2, 3]) is None
    assert zarr.parse_spatial_transform("invalid") is None


def test_read_crs__from_wkt2():
    """Test reading CRS from proj:wkt2 attribute."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    data.attrs["zarr_conventions"] = [zarr.PROJ_CONVENTION]
    data.attrs["proj:wkt2"] = CRS.from_epsg(4326).to_wkt()

    crs = ZarrConvention.read_crs(data)
    assert crs is not None
    assert crs == CRS.from_epsg(4326)


def test_read_crs__from_code():
    """Test reading CRS from proj:code attribute."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    data.attrs["zarr_conventions"] = [zarr.PROJ_CONVENTION]
    data.attrs["proj:code"] = "EPSG:4326"

    crs = ZarrConvention.read_crs(data)
    assert crs is not None
    assert crs == CRS.from_epsg(4326)


def test_read_crs__not_found():
    """Test that None is returned when no CRS is found."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])

    crs = ZarrConvention.read_crs(data)
    assert crs is None


def test_read_crs__no_convention_declared():
    """Test that CRS is not read when convention is not declared."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    # Add proj attributes but no convention declaration
    data.attrs["proj:wkt2"] = CRS.from_epsg(4326).to_wkt()

    crs = ZarrConvention.read_crs(data)
    assert crs is None


def test_read_transform__from_spatial_transform():
    """Test reading transform from spatial:transform attribute."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    data.attrs["zarr_conventions"] = [zarr.SPATIAL_CONVENTION]
    data.attrs["spatial:transform"] = [1.0, 0.0, 100.0, 0.0, -1.0, 200.0]

    transform = ZarrConvention.read_transform(data)
    assert transform is not None
    assert transform == Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0)


def test_read_transform__not_found():
    """Test that None is returned when no transform is found."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])

    transform = ZarrConvention.read_transform(data)
    assert transform is None


def test_read_transform__no_convention_declared():
    """Test that transform is not read when convention is not declared."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    # Add spatial attributes but no convention declaration
    data.attrs["spatial:transform"] = [1.0, 0.0, 100.0, 0.0, -1.0, 200.0]

    transform = ZarrConvention.read_transform(data)
    assert transform is None


def test_read_spatial_dimensions():
    """Test reading spatial dimensions from spatial:dimensions attribute."""
    data = xr.DataArray(np.random.rand(10, 20), dims=["lat", "lon"])
    data.attrs["zarr_conventions"] = [zarr.SPATIAL_CONVENTION]
    data.attrs["spatial:dimensions"] = ["lat", "lon"]

    dims = ZarrConvention.read_spatial_dimensions(data)
    assert dims == ("lat", "lon")


def test_read_spatial_dimensions__not_found():
    """Test that None is returned when no spatial dimensions are found."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])

    dims = ZarrConvention.read_spatial_dimensions(data)
    assert dims is None


def test_read_spatial_dimensions__no_convention_declared():
    """Test that spatial dims are not read when convention is not declared."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    # Add spatial attributes but no convention declaration
    data.attrs["spatial:dimensions"] = ["y", "x"]

    dims = ZarrConvention.read_spatial_dimensions(data)
    assert dims is None


# ============================================================================
# Formatting utilities
# ============================================================================


def test_format_spatial_transform():
    """Test converting Affine to [a, b, c, d, e, f] list."""
    affine = Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0)
    assert zarr.format_spatial_transform(affine) == [1.0, 0.0, 100.0, 0.0, -1.0, 200.0]


# ============================================================================
# Convention declaration
# ============================================================================


def test_add_convention_declaration():
    """Test adding a convention declaration to empty attrs."""
    attrs = {}
    zarr.add_convention_declaration(attrs, "proj")
    assert zarr.has_convention_declared(attrs, "proj") is True


def test_add_convention_declaration__idempotent():
    """Test that duplicate declarations are not added."""
    attrs = {}
    zarr.add_convention_declaration(attrs, "proj")
    zarr.add_convention_declaration(attrs, "proj")
    assert len(attrs["zarr_conventions"]) == 1


# ============================================================================
# ZarrConvention.write_crs
# ============================================================================


def test_write_crs():
    """Test writing CRS writes proj:wkt2 and declares convention."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    crs = CRS.from_epsg(4326)
    result = ZarrConvention.write_crs(data, crs=crs)
    assert zarr.has_convention_declared(result.attrs, "proj") is True
    assert "proj:wkt2" in result.attrs
    assert CRS.from_wkt(result.attrs["proj:wkt2"]) == crs


def test_write_crs__dataset():
    data = xr.Dataset(
        data_vars={
            "spatial_data": xr.DataArray(np.random.rand(10, 20), dims=["y", "x"]),
            "random_data": xr.DataArray(np.random.rand(10), dims=["p"]),
        }
    )
    crs = CRS.from_epsg(4326)
    result = ZarrConvention.write_crs(data, crs=crs)
    assert zarr.has_convention_declared(result.attrs, "proj") is True
    assert "proj:wkt2" in result.attrs
    assert CRS.from_wkt(result.attrs["proj:wkt2"]) == crs
    for variable in result.data_vars.values():
        assert not any(attr for attr in variable.attrs if attr.startswith("proj:"))


def test_write_crs__dataset__propagate_to_variables():
    data = xr.Dataset(
        data_vars={
            "spatial_data": xr.DataArray(np.random.rand(10, 20), dims=["y", "x"]),
            "random_data": xr.DataArray(np.random.rand(10), dims=["p"]),
        }
    )
    crs = CRS.from_epsg(4326)
    result = ZarrConvention.write_crs(data, crs=crs, propagate_to_variables=True)
    assert zarr.has_convention_declared(result.attrs, "proj") is True
    assert "proj:wkt2" in result.attrs
    assert CRS.from_wkt(result.attrs["proj:wkt2"]) == crs
    for variable in result.data_vars.values():
        if variable.name == "random_data":
            assert not any(attr for attr in variable.attrs if attr.startswith("proj:"))
        else:
            assert "proj:wkt2" in variable.attrs
            assert CRS.from_wkt(variable.attrs["proj:wkt2"]) == crs


def test_write_crs__ignores_grid_mapping_name():
    """Test that grid_mapping_name kwarg (CF-specific) is silently ignored."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    result = ZarrConvention.write_crs(
        data, crs=CRS.from_epsg(4326), grid_mapping_name="spatial_ref"
    )
    assert "proj:wkt2" in result.attrs


# ============================================================================
# ZarrConvention.write_transform
# ============================================================================


def test_write_transform():
    data = xr.DataArray(np.random.rand(10, 20), dims=["y", "x"])
    transform = Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0)
    result = ZarrConvention.write_transform(data, transform=transform)
    assert zarr.has_convention_declared(result.attrs, "spatial") is True
    assert result.attrs["spatial:transform"] == [1.0, 0.0, 100.0, 0.0, -1.0, 200.0]
    assert result.attrs["spatial:dimensions"] == ["y", "x"]
    assert result.attrs["spatial:shape"] == [10, 20]
    assert "spatial:bbox" in result.attrs
    assert result.attrs["spatial:registration"] == "pixel"


def test_write_transform__ignores_grid_mapping_name():
    data = xr.DataArray(np.random.rand(10, 20), dims=["y", "x"])
    transform = Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0)
    result = ZarrConvention.write_transform(
        data, transform=transform, grid_mapping_name="spatial_ref"
    )
    assert "spatial:transform" in result.attrs


def test_write_transform__dataset():
    data = xr.Dataset(
        data_vars={
            "spatial_data": xr.DataArray(np.random.rand(10, 20), dims=["y", "x"]),
            "random_data": xr.DataArray(np.random.rand(10), dims=["p"]),
        }
    )
    transform = Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0)
    result = ZarrConvention.write_transform(data, transform=transform)
    assert zarr.has_convention_declared(result.attrs, "spatial") is True
    assert result.attrs["spatial:transform"] == [1.0, 0.0, 100.0, 0.0, -1.0, 200.0]
    assert result.attrs["spatial:dimensions"] == ["y", "x"]
    assert result.attrs["spatial:shape"] == [10, 20]
    assert "spatial:bbox" in result.attrs
    assert result.attrs["spatial:registration"] == "pixel"
    for variable in result.data_vars.values():
        assert not any(attr for attr in variable.attrs if attr.startswith("spatial:"))


def test_write_transform__dataset__propagate_to_variables():
    data = xr.Dataset(
        data_vars={
            "spatial_data": xr.DataArray(np.random.rand(10, 20), dims=["y", "x"]),
            "random_data": xr.DataArray(np.random.rand(10), dims=["p"]),
        }
    )
    transform = Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0)
    result = ZarrConvention.write_transform(
        data, transform=transform, propagate_to_variables=True
    )
    assert zarr.has_convention_declared(result.attrs, "spatial") is True
    assert result.attrs["spatial:transform"] == [1.0, 0.0, 100.0, 0.0, -1.0, 200.0]
    assert result.attrs["spatial:dimensions"] == ["y", "x"]
    assert result.attrs["spatial:shape"] == [10, 20]
    assert "spatial:bbox" in result.attrs
    assert result.attrs["spatial:registration"] == "pixel"
    for variable in result.data_vars.values():
        if variable.name == "random_data":
            assert not any(
                attr for attr in variable.attrs if attr.startswith("spatial:")
            )
        else:
            assert variable.attrs["spatial:transform"] == [
                1.0,
                0.0,
                100.0,
                0.0,
                -1.0,
                200.0,
            ]
            assert variable.attrs["spatial:dimensions"] == ["y", "x"]
            assert variable.attrs["spatial:shape"] == [10, 20]
            assert "spatial:bbox" in variable.attrs
            assert variable.attrs["spatial:registration"] == "pixel"


def test_clean_convention():
    """Test cleaning attributes & encoding from a DataArray."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)

    result = ZarrConvention.write_transform(data, transform=transform)
    crs = CRS.from_epsg(4326)
    result = ZarrConvention.write_crs(result, crs=crs)

    assert ZarrConvention.clean_attrs(result.attrs) == {}
    assert ZarrConvention.clean_encoding(result.encoding) == result.encoding
    assert ZarrConvention.clean_vars(result).coords == result.coords


def test_clean_attrs__additional_conventions():
    """Test cleaning attributes from a DataArray."""
    data = xr.DataArray(np.random.rand(10, 10), dims=["y", "x"])
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)

    result = ZarrConvention.write_transform(data, transform=transform)
    crs = CRS.from_epsg(4326)
    result = ZarrConvention.write_crs(result, crs=crs)
    result.attrs["zarr_conventions"].append({"name": "other:"})

    assert ZarrConvention.clean_attrs(result.attrs) == {
        "zarr_conventions": [{"name": "other:"}]
    }
