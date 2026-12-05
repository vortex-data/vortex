// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![cfg(feature = "tokio")]

use std::future;
use std::sync::Arc;

use futures::StreamExt;
use futures::stream;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;

use super::IoStream;
use crate::VortexReadAt;
use crate::request::ByteRead;
use crate::request::IoIntent;
use crate::request::IoOwnerId;
use crate::request::IoRequest;
use crate::request::IoRequestId;
use crate::request::IoScheduler;
use crate::request::ObjectIdentity;
use crate::request::ObjectSpec;
use crate::runtime::tokio::TokioRuntime;

/// A stream whose only item waits for a fetch it submits on its first poll: the read is
/// performed only because `IoStream` drains the scheduler after that poll.
#[tokio::test]
async fn reads_demand_its_inner_stream_creates() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let bytes = ByteBuffer::from((0u8..64).collect::<Vec<_>>());
    let object = scheduler.register(ObjectSpec::read_at(
        ObjectIdentity::unique("buffer"),
        Arc::new(bytes) as Arc<dyn VortexReadAt>,
    ));
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    session.submit(
        &scope,
        object,
        IoOwnerId(0),
        &mut vec![IoRequest {
            intent: IoIntent::Fetch,
            request: IoRequestId(0),
            read: ByteRead::range(8, 4, Alignment::none()),
        }],
    )?;
    let inner = stream::once(async move {
        let mut ready = Vec::new();
        future::poll_fn(|cx| session.poll_completions(cx, &mut ready)).await?;
        let completion = ready.pop().expect("one completion");
        VortexResult::Ok(completion.result?.bytes.to_host_sync().to_vec())
    })
    .boxed();
    let mut stream = IoStream::new(inner, Arc::clone(&scheduler), TokioRuntime::current());
    let read = stream.next().await.expect("one item")?;
    assert_eq!(read, vec![8, 9, 10, 11]);
    drop(scope);
    Ok(())
}
