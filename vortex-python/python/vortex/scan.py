# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from __future__ import annotations

from typing import final

from ._lib import scan as _scan
from ._lib.arrays import Array
from ._lib.iter import ArrayIterator
from ._lib.scalar import Scalar


@final
class RepeatedScan:
    """
    A prepared scan that is optimized for repeated execution.
    """

    def __init__(self, scan: _scan.RepeatedScan) -> None:
        self._scan = scan

    def execute(
        self,
        *,
        row_range: tuple[int, int] | None = None,
        indices: Array | None = None,
    ) -> ArrayIterator:
        """Execute the scan returning a :class:`vortex.ArrayIterator`.

        Parameters
        ----------
        row_range : tuple[int, int] | None
            Tuple is interpreted as [start, stop).
        indices : :class:`vortex.Array` | None
            Sorted, non-null row indices to read, intersected with ``row_range`` and any indices
            configured when preparing this scan.

        Examples
        --------

        Scan a file with a structured column and nulls at multiple levels and in multiple columns.

        >>> import vortex as vx
        >>> import vortex.expr as ve
        >>> a = vx.array([
        ...     {'name': 'Joseph', 'age': 25},
        ...     {'name': None, 'age': 31},
        ...     {'name': 'Angela', 'age': None},
        ...     {'name': 'Mikhail', 'age': 57},
        ...     {'name': None, 'age': None},
        ... ])
        >>> vx.io.write(a, "a.vortex")
        >>> scan = vx.open("a.vortex").to_repeated_scan()
        >>> scan.execute(row_range=(1, 3)).read_all().to_arrow_array()
        <pyarrow.lib.StructArray object at ...>
        -- is_valid: all not null
        -- child 0 type: string_view
          [
            null,
            "Angela"
          ]
        -- child 1 type: int64
          [
            31,
            null
          ]
        """
        if row_range is None:
            start, stop = None, None
        else:
            start, stop = row_range
        return self._scan.execute(start=start, stop=stop, indices=indices)

    def scalar_at(self, index: int) -> Scalar:
        """Fetch a scalar from the scan returning a :class:`vortex.Scalar`.

        Parameters
        ----------
        index : int
            The row index to fetch. Raises an :class:`IndexError` if out of bounds or
            if the given row index was not included in the scan.

        Examples
        --------

        Scan a file with a structured column and nulls at multiple levels and in multiple columns.

        >>> import vortex as vx
        >>> import vortex.expr as ve
        >>> a = vx.array([
        ...     {'name': 'Joseph', 'age': 25},
        ...     {'name': None, 'age': 31},
        ...     {'name': 'Angela', 'age': None},
        ...     {'name': 'Mikhail', 'age': 57},
        ...     {'name': None, 'age': None},
        ... ])
        >>> vx.io.write(a, "a.vortex")
        >>> scan = vx.open("a.vortex").to_repeated_scan()
        >>> scan.scalar_at(1)
        <vortex.StructScalar object at ...>
        """
        return self._scan.scalar_at(index)
