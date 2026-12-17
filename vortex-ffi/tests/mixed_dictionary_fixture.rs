// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#[cfg(test)]
#[path = "support/mixed_dictionary.rs"]
mod mixed_dictionary;

#[cfg(test)]
mod tests {
    use futures::TryStreamExt;
    use rstest::rstest;
    use vortex::VortexSessionDefault;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::Dict;
    use vortex::array::arrays::Primitive;
    use vortex::array::arrays::VarBinView;
    use vortex::array::assert_arrays_eq;
    use vortex::buffer::ByteBuffer;
    use vortex::error::VortexResult;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::io::runtime::BlockingRuntime;
    use vortex::io::session::RuntimeSessionExt;
    use vortex::session::VortexSession;
    use vortex_ffi::ffi_runtime;

    use super::mixed_dictionary;

    #[rstest]
    #[case::integers(false)]
    #[case::strings(true)]
    fn mixed_dictionary_fixture_encodings_and_values(#[case] strings: bool) -> VortexResult<()> {
        let session = VortexSession::default().with_handle(ffi_runtime().handle());
        let filename = if strings {
            "mixed-dictionary-strings.vortex"
        } else {
            "mixed-dictionary.vortex"
        };
        let bytes = std::fs::read(format!(
            "{}/test/data/{filename}",
            env!("CARGO_MANIFEST_DIR")
        ))?;
        let file = session
            .open_options()
            .open_buffer(ByteBuffer::from(bytes))?;
        let chunks: Vec<_> =
            ffi_runtime().block_on(file.scan()?.into_array_stream()?.try_collect())?;
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].is::<Dict>());
        if strings {
            assert!(chunks[1].is::<VarBinView>());
        } else {
            assert!(chunks[1].is::<Primitive>());
        }
        let expected = if strings {
            mixed_dictionary::string_fixture_arrays()?
        } else {
            mixed_dictionary::fixture_arrays()?
        };
        let mut ctx = session.create_execution_ctx();
        for (chunk, expected) in chunks.iter().zip(expected) {
            assert_arrays_eq!(chunk, expected, &mut ctx);
        }
        Ok(())
    }
}
