// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include <vortex/cudf.hpp>

namespace vortex::cudf::internal {
TypeSupport supported_schema(const ArrowSchema &schema, bool root);
void validate_export_fields(const Session &session,
                            const std::vector<StructField> &fields,
                            const SourcePartitionSpec &spec);
}
