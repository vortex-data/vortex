// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Objects: what a scheduler reads from.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use crate::CoalesceConfig;
use crate::Openable;
use crate::ReadAtOpenable;
use crate::VortexReadAt;

/// An object registered with one [`IoScheduler`](super::IoScheduler).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjectId(pub u32);

/// What the bytes are. Equal identities are the same bytes, so their reads are shared.
///
/// `scope` is the host's credential scope. There is no constructor from a path alone.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ObjectIdentity {
    /// Where the bytes live, such as a URI.
    pub location: Arc<str>,
    /// The object's version, when the store has one.
    pub version: Option<Arc<str>>,
    /// The host's credential scope.
    pub scope: Arc<[u8]>,
}

impl ObjectIdentity {
    /// An identity no other object has, for bytes with no location of their own, such as an
    /// in-memory buffer. `kind` names them in diagnostics.
    pub fn unique(kind: &str) -> Arc<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        Arc::new(Self {
            location: format!("{kind}#{id}").into(),
            version: None,
            scope: Arc::from([]),
        })
    }
}

/// An object to register: its identity, how to open it, and the limits on its reads.
#[derive(Clone)]
pub struct ObjectSpec {
    /// What the bytes are.
    pub identity: Arc<ObjectIdentity>,
    /// How [`IoStream`](crate::runtime::IoStream) opens the object. `None` when only the host's
    /// own adapter can read it.
    pub open: Option<Arc<dyn Openable>>,
    /// Slots for this object's reads: at most this many are in flight at once.
    pub concurrency: usize,
    /// How nearby reads of this object coalesce, or `None` to read each request alone.
    pub coalesce: Option<CoalesceConfig>,
    /// The object's length, from listing or table metadata.
    pub len: Option<u64>,
}

impl ObjectSpec {
    /// An object opened through `open`, with the limits it gives, of `len` bytes when known.
    pub fn openable(
        identity: Arc<ObjectIdentity>,
        open: Arc<dyn Openable>,
        len: Option<u64>,
    ) -> Self {
        Self {
            identity,
            concurrency: open.concurrency(),
            coalesce: open.coalesce_config(),
            open: Some(open),
            len,
        }
    }

    /// An object read through `read`, with the read's own concurrency and coalescing.
    pub fn read_at(identity: Arc<ObjectIdentity>, read: Arc<dyn VortexReadAt>) -> Self {
        Self {
            concurrency: read.concurrency(),
            coalesce: read.coalesce_config(),
            open: Some(Arc::new(ReadAtOpenable::new(
                Arc::clone(&identity.location),
                read,
            ))),
            identity,
            len: None,
        }
    }
}

impl fmt::Debug for ObjectSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObjectSpec")
            .field("identity", &self.identity)
            .field("concurrency", &self.concurrency)
            .field("coalesce", &self.coalesce)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}
