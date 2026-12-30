// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::io::Write;

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::messages::CustomMetadata;
use crate::messages::EncoderMessage;
use crate::messages::MessageEncoder;

pub struct SyncMessageWriter<W> {
    write: W,
    encoder: MessageEncoder,
}

impl<W: Write> SyncMessageWriter<W> {
    pub fn new(write: W, session: &VortexSession) -> Self {
        Self {
            write,
            encoder: MessageEncoder::new(session.clone()),
        }
    }

    pub fn write_message(&mut self, message: EncoderMessage) -> VortexResult<()> {
        self.write_message_with_metadata(message, None)
    }

    /// Flush the underlying writer without closing it.
    pub fn flush(&mut self) -> VortexResult<()> {
        Ok(self.write.flush()?)
    }

    /// Write a message with optional application metadata in its header.
    pub fn write_message_with_metadata(
        &mut self,
        message: EncoderMessage<'_>,
        metadata: Option<&CustomMetadata>,
    ) -> VortexResult<()> {
        for buffer in self.encoder.encode_with_metadata(message, metadata)? {
            self.write.write_all(&buffer)?;
        }
        Ok(())
    }
}
