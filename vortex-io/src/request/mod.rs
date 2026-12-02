// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Declarative reads, and the scheduler that forms them into physical reads.
//!
//! A request names bytes of an object, a [`ByteRead`], never a format's segment. A worker submits
//! requests through its [`IoSession`] under an [`IoScope`], naming the [`ObjectId`] the scheduler
//! gave the object, and [flushes](IoSession::flush) them before it yields. The [`IoScheduler`]
//! performs no I/O: a host drains
//! [`take_reads`](IoScheduler::take_reads) after every poll and every completion, performs each
//! [`PhysicalRead`], and hands the result back with [`complete`](IoScheduler::complete).

mod coalesce;
mod object;
mod scheduler;

use std::hash::Hash;
use std::hash::Hasher;

pub use coalesce::coalesce;
pub use object::ObjectId;
pub use object::ObjectIdentity;
pub use object::ObjectSpec;
pub use scheduler::IoScheduler;
pub use scheduler::IoScope;
pub use scheduler::IoSession;
pub use scheduler::ObjectRegistration;
pub use scheduler::PhysicalRead;
pub use scheduler::PhysicalReadId;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;

/// Consumer-chosen label for one request, unique within the issuing object.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IoRequestId(pub u32);

/// What storage needs to return bytes, and nothing else. `Eq` and `Hash` ignore `alignment`.
#[derive(Copy, Clone, Debug)]
pub enum ByteRead {
    /// `len` bytes from `offset`.
    Range {
        /// The first byte.
        offset: u64,
        /// The number of bytes.
        len: u32,
        /// The alignment of the delivered buffer.
        alignment: Alignment,
    },
    /// The last `len` bytes. The result carries the object's length.
    Suffix {
        /// The number of bytes.
        len: u32,
    },
}

impl ByteRead {
    /// `len` bytes from `offset`, delivered at `alignment`.
    pub fn range(offset: u64, len: u32, alignment: Alignment) -> Self {
        Self::Range {
            offset,
            len,
            alignment,
        }
    }

    /// The number of bytes the read returns.
    pub fn len(&self) -> u32 {
        match self {
            Self::Range { len, .. } | Self::Suffix { len } => *len,
        }
    }

    /// Whether the read returns no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl PartialEq for ByteRead {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Range { offset, len, .. },
                Self::Range {
                    offset: other_offset,
                    len: other_len,
                    ..
                },
            ) => offset == other_offset && len == other_len,
            (Self::Suffix { len }, Self::Suffix { len: other_len }) => len == other_len,
            _ => false,
        }
    }
}

impl Eq for ByteRead {}

impl Hash for ByteRead {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Range { offset, len, .. } => (0u8, offset, len).hash(state),
            Self::Suffix { len } => (1u8, len).hash(state),
        }
    }
}

/// A read of one object: the demand entry, and the key equal requests share.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReadTarget {
    /// The object read.
    pub object: ObjectId,
    /// The bytes read.
    pub read: ByteRead,
}

/// A stage's reason for registering bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum IoIntent {
    /// Required bytes, delivered to the requesting owner.
    Fetch,
    /// Optional bytes a later fetch of the same scope is expected to need.
    Prefetch,
    /// Coalescing interest only; never starts a read of its own.
    Announce,
}

/// One request: a consumer-chosen id and the bytes it names. The object is the requesting
/// chain's, added by the worker on submission.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IoRequest {
    /// Required delivery, background prefetch, or coalescing-only interest.
    pub intent: IoIntent,
    /// Identifies the request within the issuing object.
    pub request: IoRequestId,
    /// What to fetch.
    pub read: ByteRead,
}

/// Requests an object publishes together, each exactly once.
pub type IoBatch = Vec<IoRequest>;

/// Opaque owner identity chosen by the caller, unique within an [`IoSession`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IoOwnerId(pub u64);

/// The bytes of one read.
#[derive(Clone, Debug)]
pub struct ReadResult {
    /// The bytes, possibly not yet resident on the host.
    pub bytes: BufferHandle,
    /// The object's length. Set for `Suffix`, also when it was issued as a `Range`.
    pub object_len: Option<u64>,
}

impl ReadResult {
    /// The bytes of a read that does not report the object's length.
    pub fn bytes(bytes: BufferHandle) -> Self {
        Self {
            bytes,
            object_len: None,
        }
    }
}

/// One finished request: its owner, its request identity, and the answer.
pub struct Completion {
    /// The owner that submitted the request.
    pub owner: IoOwnerId,
    /// The request's consumer-chosen id.
    pub request: IoRequestId,
    /// The bytes, or the read error, which fails the scope.
    pub result: VortexResult<ReadResult>,
}

/// Receives fulfilled requests. Implementations only store; they never compute here.
pub trait IoConsumer {
    /// Stores the result for `request`.
    ///
    /// The driver only delivers fetches the consumer published, so anything else is a driver
    /// bug and the consumer may panic.
    fn set_io_result(&mut self, request: IoRequestId, result: BufferHandle);

    /// Stores the whole result for `request`, with what the read learned about its object. A
    /// consumer that needs the object's length from a [`ByteRead::Suffix`] overrides this; the
    /// default keeps only the bytes.
    fn set_io_read(&mut self, request: IoRequestId, result: ReadResult) {
        self.set_io_result(request, result.bytes);
    }
}

/// One outstanding request at a time, with ids that never repeat within the owner.
///
/// A consumer that issues requests one after another keeps its id allocation, its in-flight
/// request, and the delivered result here, so its own state carries none of them.
#[derive(Default)]
pub struct IoSlot {
    next_id: u32,
    request: Option<IoRequest>,
    result: Option<BufferHandle>,
}

impl IoSlot {
    /// Issues a fetch of `read` with a fresh id. Panics if one is already outstanding or its
    /// result has not been taken, since that is a bug in the owner.
    pub fn issue(&mut self, read: ByteRead) -> IoBatch {
        if self.request.is_some() || self.result.is_some() {
            vortex_panic!("IoSlot: issue while a request is outstanding");
        }
        let request = IoRequest {
            intent: IoIntent::Fetch,
            request: IoRequestId(self.next_id),
            read,
        };
        self.next_id += 1;
        self.request = Some(request);
        vec![request]
    }

    /// Whether the issued request is still undelivered.
    pub fn is_waiting(&self) -> bool {
        self.request.is_some()
    }

    /// Stores the result for the in-flight request. Panics on an unknown id, since the driver
    /// only delivers requests that are outstanding.
    pub fn deliver(&mut self, id: IoRequestId, result: BufferHandle) {
        if self
            .request
            .take_if(|request| request.request == id)
            .is_none()
        {
            vortex_panic!("IoSlot: delivery of {id:?}, which is not outstanding");
        }
        self.result = Some(result);
    }

    /// The delivered result, once.
    pub fn take(&mut self) -> Option<BufferHandle> {
        self.result.take()
    }
}

#[cfg(test)]
mod tests;
