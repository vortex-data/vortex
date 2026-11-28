# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

.PHONY: serve clean-web

web/pkg: $(shell find src -name '*.rs') Cargo.toml
	wasm-pack build --target web --out-dir web/pkg -- --no-default-features

serve: web/pkg
	@echo "Open http://localhost:8000"
	cd web && python3 -m http.server

clean-web:
	rm -rf web/pkg
