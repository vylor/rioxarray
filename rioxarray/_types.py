"""
Type definitions for rioxarray.

"""

from typing import TypeVar

import xarray

XDataT = TypeVar("XDataT", xarray.DataArray, xarray.Dataset)
