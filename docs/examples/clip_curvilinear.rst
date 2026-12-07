Clipping a Curvilinear Grid
===========================

A curvilinear grid uses two-dimensional longitude and latitude coordinates.
Unlike a raster with an affine transform, its cells cannot be located using
one-dimensional x and y axes. Use an xarray coordinate mask to keep cells
whose centers are inside the bounds.

.. code-block:: python

   import xarray as xr

   data = xr.DataArray(
       [[1, 2, 3], [4, 5, 6]],
       dims=("row", "col"),
       coords={
           "longitude": (("row", "col"), [[10, 11, 12], [10.5, 11.5, 12.5]]),
           "latitude": (("row", "col"), [[50, 50, 50], [51, 51, 51]]),
       },
   )
   inside = (
       (data.longitude >= 11)
       & (data.longitude <= 12)
       & (data.latitude >= 50)
       & (data.latitude <= 51)
   )
   clipped = data.where(inside, drop=True)

The result drops rows or columns that contain no selected cells and masks
remaining cells outside the bounds. Here it contains the rows ``[2, 3]`` and
``[5, NaN]``. The integer values are promoted to a floating-point type to
represent the missing cell. For a raster on a regular affine grid, use
:doc:`clip_geom` to clip it by geometry.
