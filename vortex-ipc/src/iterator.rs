// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::io::Read;
use std::io::Write;
use std::vec::IntoIter;

use bytes::Bytes;
use bytes::BytesMut;
use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_array::iter::ArrayIterator;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::messages::ArrayMetadataFn;
use crate::messages::CustomMetadata;
use crate::messages::DecoderMessage;
use crate::messages::EncoderMessage;
use crate::messages::MessageEncoder;
use crate::messages::SyncMessageReader;

/// An [`ArrayIterator`] for reading messages off an IPC stream.
pub struct SyncIPCReader<R: Read> {
    reader: SyncMessageReader<R>,
    stream_metadata: Option<CustomMetadata>,
    dtype: DType,
    session: VortexSession,
}

impl<R: Read> SyncIPCReader<R> {
    pub fn try_new(read: R, session: &VortexSession) -> VortexResult<Self> {
        let mut reader = SyncMessageReader::new(read);
        let dtype = DecoderMessage::decode_dtype(reader.next().transpose()?, session)?;
        Ok(Self {
            stream_metadata: reader.take_custom_metadata(),
            reader,
            dtype,
            session: session.clone(),
        })
    }

    /// Application metadata from the initial DType message.
    pub fn stream_metadata(&self) -> Option<&CustomMetadata> {
        self.stream_metadata.as_ref()
    }

    /// Application metadata from the last array message. Read this after a successful `next`.
    pub fn array_metadata(&self) -> Option<&CustomMetadata> {
        self.reader.custom_metadata()
    }
}

impl<R: Read> ArrayIterator for SyncIPCReader<R> {
    fn dtype(&self) -> &DType {
        &self.dtype
    }
}

impl<R: Read> Iterator for SyncIPCReader<R> {
    type Item = VortexResult<ArrayRef>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(
            self.reader
                .next()?
                .and_then(|msg| msg.decode_array(&self.dtype, &self.session)),
        )
    }
}

/// A trait for converting an [`ArrayIterator`] into an IPC stream.
pub trait ArrayIteratorIPC {
    fn into_ipc(self, session: &VortexSession) -> VortexResult<ArrayIteratorIPCBytes>
    where
        Self: Sized;

    /// Set stream metadata and call `array_metadata` once per array, including empty arrays.
    fn into_ipc_with_metadata(
        self,
        session: &VortexSession,
        stream_metadata: Option<CustomMetadata>,
        array_metadata: impl FnMut(&ArrayRef) -> Option<CustomMetadata> + 'static,
    ) -> VortexResult<ArrayIteratorIPCBytes>
    where
        Self: ArrayIterator + Sized + 'static,
    {
        let mut encoder = MessageEncoder::new(session.clone());
        let buffers = encoder.encode_with_metadata(
            EncoderMessage::DType(self.dtype()),
            stream_metadata.as_ref(),
        )?;
        Ok(ArrayIteratorIPCBytes {
            inner: Box::new(self),
            array_metadata: Box::new(array_metadata),
            encoder,
            buffers: buffers.into_iter(),
        })
    }

    fn write_ipc<W: Write>(self, write: W, session: &VortexSession) -> VortexResult<W>
    where
        Self: Sized;
}

impl<I: ArrayIterator + 'static> ArrayIteratorIPC for I {
    fn into_ipc(self, session: &VortexSession) -> VortexResult<ArrayIteratorIPCBytes>
    where
        Self: Sized,
    {
        self.into_ipc_with_metadata(session, None, |_| None)
    }

    fn write_ipc<W: Write>(self, mut write: W, session: &VortexSession) -> VortexResult<W>
    where
        Self: Sized,
    {
        let mut stream = self.into_ipc(session)?;
        for buffer in &mut stream {
            write.write_all(buffer?.as_ref())?;
        }
        Ok(write)
    }
}

pub struct ArrayIteratorIPCBytes {
    inner: Box<dyn ArrayIterator + 'static>,
    array_metadata: ArrayMetadataFn,
    encoder: MessageEncoder,
    buffers: IntoIter<Bytes>,
}

impl ArrayIteratorIPCBytes {
    /// Collects the IPC bytes into a single `Bytes`.
    pub fn collect_to_buffer(self) -> VortexResult<Bytes> {
        let buffers: Vec<Bytes> = self.try_collect()?;
        let mut buffer = BytesMut::with_capacity(buffers.iter().map(|b| b.len()).sum());
        for buf in buffers {
            buffer.extend_from_slice(buf.as_ref());
        }
        Ok(buffer.freeze())
    }
}

impl Iterator for ArrayIteratorIPCBytes {
    type Item = VortexResult<Bytes>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(buffer) = self.buffers.next() {
                return Some(Ok(buffer));
            }
            match self.inner.next()?.and_then(|chunk| {
                let metadata = (self.array_metadata)(&chunk);
                self.encoder
                    .encode_with_metadata(EncoderMessage::Array(&chunk), metadata.as_ref())
            }) {
                Ok(buffers) => self.buffers = buffers.into_iter(),
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

#[cfg(test)]
mod test {
    use std::io::Cursor;

    use vortex_array::IntoArray as _;
    use vortex_array::VortexSessionExecute;
    use vortex_array::assert_arrays_eq;
    use vortex_array::iter::ArrayIterator;
    use vortex_array::iter::ArrayIteratorExt;
    use vortex_buffer::buffer;

    use super::*;
    use crate::test::SESSION;

    #[test]
    fn test_sync_stream() -> VortexResult<()> {
        let array = buffer![1i32, 2, 3].into_array();
        let ipc_buffer = array
            .to_array_iterator()
            .into_ipc(&SESSION)?
            .collect_to_buffer()?;

        let reader = SyncIPCReader::try_new(Cursor::new(ipc_buffer), &SESSION)?;

        assert_eq!(reader.dtype(), array.dtype());
        let result = reader.read_all()?;
        assert_arrays_eq!(result, array, &mut SESSION.create_execution_ctx());

        Ok(())
    }
}
