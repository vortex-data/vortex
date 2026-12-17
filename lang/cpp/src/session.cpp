// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "vortex/session.hpp"
#include "vortex/error.hpp"

#include <vortex.h>

namespace vortex {

void Session::Deleter::operator()(vx_session *ptr) const noexcept {
    vx_session_free(ptr);
}

Session::Session() : handle_(vx_session_new()) {
}

Session Session::adopt(vx_session *owned) {
    if (owned == nullptr) {
        throw VortexException("Cannot adopt a null Vortex session", ErrorCode::InvalidArgument);
    }
    return detail::Access::adopt<Session>(std::unique_ptr<vx_session, Deleter>(owned));
}

Session::Session(const Session &other) : handle_(vx_session_clone(other.handle_.get())) {
}

Session &Session::operator=(const Session &other) {
    if (this != &other) {
        handle_.reset(vx_session_clone(other.handle_.get()));
    }
    return *this;
}

void Session::enable_edition(std::string_view name) {
    vx_error *error = nullptr;
    vx_session_enable_edition(handle_.get(), detail::to_view(name), &error);
    detail::throw_on_error(error);
}

} // namespace vortex
