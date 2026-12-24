# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

import pyarrow as pa

from ._lib.arrays import Array
from ._lib.expr import Expr
from ._lib.iter import ArrayIterator

# TypeAliases do not support __doc__.
IntoProjection: TypeAlias = Expr | list[str] | None
IntoArrayIterator: TypeAlias = Array | ArrayIterator | pa.Table | pa.RecordBatchReader

if TYPE_CHECKING:
    import numpy as np

    IntoRowIndices: TypeAlias = Array | pa.Array[Any] | pa.ChunkedArray[Any] | np.ndarray[Any, Any] | Sequence[int]
else:
    IntoRowIndices: TypeAlias = Array | pa.Array | pa.ChunkedArray | Sequence[int]

# If you make an intersphinx reference to pyarrow.RecordBatchReader in the return type of a function
# *and also* use the IntoProjection type alias in a parameter type, Sphinx thinks the type alias
# does not exist.
#
# Indirecting the intersphinx reference by way of a type alias avoids this bug.
#
# I failed to produce a small enough test case to report this bug.
RecordBatchReader: TypeAlias = pa.RecordBatchReader
Table: TypeAlias = pa.Table
