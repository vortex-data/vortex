// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include "vortex/common.hpp"

#include <vortex.h>

#include <memory>
#include <string_view>

namespace vortex {

/**
 * A handle to a Vortex session, registry of encodings and compute kernels.
 * Copying shares the underlying session, including its path-keyed footer cache.
 */
class Session {
public:
    Session();

    /** Adopt a non-null owned C session, including one from vx_cuda_session_new(). */
    static Session adopt(vx_session *owned);

    Session(const Session &other);
    Session(Session &&) noexcept = default;
    Session &operator=(const Session &other);
    Session &operator=(Session &&) noexcept = default;

    /**
     * Enable a registered edition by name, for example `VX_EDITION_CORE_2025_10_0`.
     * New sessions enable core but not preview. Pass `VX_EDITION_DEFAULT_PREVIEW` to opt in.
     * This replaces the enabled edition of the same family on the shared session.
     * Call before opening a Writer. Use separate sessions for overlapping writes with different editions.
     * Throws VortexException for an unknown edition name.
     */
    void enable_edition(std::string_view name);

private:
    friend struct detail::Access;

    struct Deleter {
        void operator()(vx_session *ptr) const noexcept;
    };
    explicit Session(std::unique_ptr<vx_session, Deleter> owned) : handle_(std::move(owned)) {
    }
    std::unique_ptr<vx_session, Deleter> handle_;
};

} // namespace vortex
