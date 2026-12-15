# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Stream Vortex arrays and optional binary metadata over Python file-like objects."""

from vortex._lib.serde import StreamReader, StreamWriter

__all__ = ["StreamReader", "StreamWriter"]
