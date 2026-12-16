# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# /// script
# dependencies = ["substrait-protobuf==0.79.0"]
# ///
"""Regenerate the URI-based descriptor with uv run --script from any directory."""

from pathlib import Path

from google.protobuf.descriptor import FileDescriptor
from google.protobuf.descriptor_pb2 import FileDescriptorSet
from substrait.extended_expression_pb2 import DESCRIPTOR


def main() -> None:
    descriptors = FileDescriptorSet()
    seen: set[str] = set()

    def collect(file: FileDescriptor) -> None:
        if file.name in seen or file.name.startswith("google/protobuf/"):
            return
        seen.add(file.name)
        for dependency in file.dependencies:
            collect(dependency)
        file.CopyToProto(descriptors.file.add())

    collect(DESCRIPTOR)
    root = Path(__file__).resolve().parents[1]
    path = root / "vortex-python/python/vortex/arrow/expression_schema.pb"
    path.write_bytes(descriptors.SerializeToString(deterministic=True))


if __name__ == "__main__":
    main()
