// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Optional lifetime-accounted assembly of bounded host transport fragments.

use std::alloc::Layout;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use vortex::buffer::ByteBuffer;
use vortex::buffer::ByteBufferMut;
use vortex::error::VortexError;

use super::*;
use crate::error::invalid_argument;

pub(super) struct AssemblyBudget {
    max_logical: usize,
    limit: usize,
    used: AtomicUsize,
}

impl AssemblyBudget {
    pub(super) fn new(limits: vx_host_read_assembly_limits) -> VortexResult<Self> {
        vortex_ensure!(limits.max_logical_read_bytes > 0 && limits.max_live_bytes > 0,
            External: invalid_argument("host assembly bounds must be nonzero"));
        vortex_ensure!(limits.max_logical_read_bytes <= limits.max_live_bytes,
            External: invalid_argument("host assembly logical bound exceeds live byte bound"));
        let limit = usize::try_from(limits.max_live_bytes)
            .ok().filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| vortex_err!(External: invalid_argument("host assembly live byte bound exceeds platform allocation capacity")))?;
        let max_logical = usize::try_from(limits.max_logical_read_bytes)
            .map_err(|_| vortex_err!(External: invalid_argument("host assembly logical bound exceeds platform capacity")))?;
        Ok(Self {
            max_logical,
            limit,
            used: AtomicUsize::new(0),
        })
    }

    pub(super) fn reserve(
        self: &Arc<Self>,
        request: ReadAtRequest,
        charge: usize,
    ) -> VortexResult<Option<Lease>> {
        if charge == 0 {
            return Ok(None);
        }
        vortex_ensure!(charge <= self.limit,
            External: invalid_argument(format!("host assembly allocation exceeds live byte bound: offset={} length={} allocation={} max_live_bytes={}",
            request.offset, request.length, charge, self.limit)));
        self.used.try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(charge).filter(|&next| next <= self.limit)
        }).map_err(|used| vortex_err!("host assembly live byte budget unavailable: offset={} length={} allocation={} live_bytes={} max_live_bytes={}",
            request.offset, request.length, charge, used, self.limit))?;
        Ok(Some(Lease {
            budget: Arc::clone(self),
            charge,
        }))
    }

    #[cfg(test)]
    pub(super) fn used(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }
}

pub(super) struct Lease {
    budget: Arc<AssemblyBudget>,
    charge: usize,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.charge, Ordering::AcqRel);
    }
}

// Field order is intentional: storage must be freed before its budget is returned.
struct PendingAssembly {
    buffer: ByteBufferMut,
    lease: Option<Lease>,
}

struct AssemblyOwner {
    buffer: ByteBuffer,
    _lease: Option<Lease>,
}

impl AsRef<[u8]> for AssemblyOwner {
    fn as_ref(&self) -> &[u8] {
        self.buffer.as_slice()
    }
}

impl HostReader {
    pub(super) fn new_with_assembly(
        owner: Arc<Owner>,
        session: &VortexSession,
        limits: vx_host_read_assembly_limits,
    ) -> VortexResult<Self> {
        let mut reader = Self::new(owner, session)?;
        reader.assembly = Some(Arc::new(AssemblyBudget::new(limits)?));
        Ok(reader)
    }

    /// Validate the logical request and the allocator's exact over-allocation arithmetic.
    pub(super) fn assembly_plan(
        &self,
        request: ReadAtRequest,
        budget: &AssemblyBudget,
    ) -> VortexResult<(usize, usize)> {
        let opts = &self.owner.0;
        let length = u64::try_from(request.length)
            .map_err(|_| vortex_err!(External: invalid_argument(format!("host assembly length exceeds u64: offset={} length={}", request.offset, request.length))))?;
        let end = request.offset.checked_add(length)
            .ok_or_else(|| vortex_err!(External: invalid_argument(format!("host assembly range overflow: offset={} length={}", request.offset, request.length))))?;
        vortex_ensure!(end <= opts.size, External: invalid_argument(format!("host assembly range exceeds source size: offset={} length={} size={}", request.offset, request.length, opts.size)));
        vortex_ensure!(request.length <= budget.max_logical,
            External: invalid_argument(format!("host assembly range exceeds logical byte bound: offset={} length={} max_logical_read_bytes={}", request.offset, request.length, budget.max_logical)));
        let alignment = request.alignment.as_usize();
        let actual_alignment = alignment.max(Alignment::DEFAULT_ALIGNMENT.as_usize());
        let charge = if request.length == 0 {
            Layout::from_size_align(0, actual_alignment)
                .map_err(|_| vortex_err!(External: invalid_argument(format!("host assembly invalid empty alignment: offset={} alignment={}", request.offset, alignment))))?;
            0
        } else {
            let charge = request.length.checked_add(actual_alignment)
                .ok_or_else(|| vortex_err!(External: invalid_argument(format!("host assembly allocation overflow: offset={} length={} alignment={}", request.offset, request.length, alignment))))?;
            Layout::from_size_align(charge, 1)
                .map_err(|_| vortex_err!(External: invalid_argument(format!("host assembly allocation exceeds platform limit: offset={} length={} alignment={}", request.offset, request.length, alignment))))?;
            charge
        };
        let fragment_bound = opts.max_read_bytes as usize;
        let step = if request.length > fragment_bound {
            vortex_ensure!(alignment <= fragment_bound,
                External: invalid_argument(format!("host assembly alignment exceeds fragment bound: offset={} length={} alignment={} max_read_bytes={}", request.offset, request.length, alignment, fragment_bound)));
            fragment_bound / alignment * alignment
        } else {
            fragment_bound
        };
        Ok((charge, step))
    }

    /// Small logical requests share one bounded transport callback. Keep their allocations
    /// charged until the last buffer clone is dropped, just like fragmented large reads.
    pub(super) fn read_assembled_batch(
        &self,
        requests: Arc<[ReadAtRequest]>,
    ) -> BoxFuture<'static, VortexResult<Vec<BufferHandle>>> {
        let reader = self.clone();
        async move {
            if requests.len() == 1 {
                return Ok(vec![reader.read_assembled(requests[0]).await?]);
            }
            let budget = reader
                .assembly
                .as_ref()
                .ok_or_else(|| vortex_err!("missing host assembly budget"))?;
            let opts = &reader.owner.0;
            vortex_ensure!(requests.len() <= opts.max_batch_ranges as usize,
                External: invalid_argument("host assembly batch exceeds range bound"));
            vortex_ensure!(requests.iter().all(|r| r.length <= opts.max_read_bytes as usize),
                External: invalid_argument("host assembly batch exceeds fragment bound"));
            let total = requests.iter().try_fold(0u32, |total, request| {
                u32::try_from(request.length)
                    .ok()
                    .and_then(|n| total.checked_add(n))
                    .ok_or_else(
                        || vortex_err!(External: invalid_argument("host assembly batch byte overflow")),
                    )
            })?;
            vortex_ensure!(total <= opts.max_inflight_bytes,
                External: invalid_argument("host assembly batch exceeds in-flight byte bound"));
            let mut leases = Vec::with_capacity(requests.len());
            for &request in requests.iter() {
                let (charge, _) = reader.assembly_plan(request, budget)?;
                leases.push(budget.reserve(request, charge)?);
            }
            let callbacks = Arc::clone(&reader.callbacks)
                .acquire_owned()
                .await
                .map_err(|err| vortex_err!("host assembly callback admission closed: {err}"))?;
            let bytes = Arc::clone(&reader.bytes)
                .acquire_many_owned(total)
                .await
                .map_err(|err| vortex_err!("host assembly byte admission closed: {err}"))?;
            // Leases move into the job with all writable storage. Cancellation cannot return
            // the assembly budget while a callback is still writing its destinations.
            let handle = reader.handle.clone();
            handle
                .spawn_blocking(move || {
                    let _permits = (callbacks, bytes);
                    let mut pending = requests
                        .iter()
                        .zip(leases)
                        .map(|(request, lease)| PendingAssembly {
                            buffer: reader
                                .allocator
                                .with_capacity_aligned::<u8>(request.length, request.alignment),
                            lease,
                        })
                        .collect::<Vec<_>>();
                    let mut ranges = requests
                        .iter()
                        .zip(pending.iter_mut())
                        .map(|(request, target)| vx_host_read_range {
                            offset: request.offset,
                            destination: target.buffer.as_mut_ptr(),
                            length: request.length,
                            bytes_read: 0,
                        })
                        .collect::<Vec<_>>();
                    let callback = reader
                        .owner
                        .0
                        .read_ranges
                        .ok_or_else(|| vortex_err!("missing read callback"))?;
                    let mut error = [0u8; 1024];
                    // SAFETY: all buffers, leases, descriptors and the context are owned by this
                    // blocking job until the synchronous callback has drained.
                    let status = unsafe {
                        callback(
                            reader.owner.0.context,
                            ranges.as_mut_ptr(),
                            ranges.len(),
                            error.as_mut_ptr().cast(),
                            error.len(),
                        )
                    };
                    if status != 0 {
                        let end = error.iter().position(|&b| b == 0).unwrap_or(error.len());
                        return Err(io::Error::other(format!(
                            "host assembly callback failed ({status}): {}",
                            String::from_utf8_lossy(&error[..end])
                        ))
                        .into());
                    }
                    for ((range, request), target) in
                        ranges.iter().zip(requests.iter()).zip(pending.iter())
                    {
                        if range.bytes_read != request.length
                            || range.length != request.length
                            || range.offset != request.offset
                            || range.destination != target.buffer.as_ptr().cast_mut()
                        {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "host assembly did not complete the exact requested range",
                            )
                            .into());
                        }
                    }
                    Ok(pending
                        .into_iter()
                        .zip(requests.iter())
                        .map(|(mut target, request)| {
                            // SAFETY: the callback reported initialization of this exact allocation.
                            unsafe { target.buffer.set_len(request.length) };
                            let owner = AssemblyOwner {
                                buffer: target.buffer.freeze(),
                                _lease: target.lease,
                            };
                            BufferHandle::new_host(ByteBuffer::from_bytes_aligned(
                                Bytes::from_owner(owner),
                                request.alignment,
                            ))
                        })
                        .collect())
                })
                .await
        }
        .boxed()
    }

    pub(super) fn read_assembled(
        &self,
        request: ReadAtRequest,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let reader = self.clone();
        async move {
            let budget = reader.assembly.as_ref()
                .ok_or_else(|| vortex_err!("missing host assembly budget"))?;
            let (charge, step) = reader.assembly_plan(request, budget)?;
            // Never await retained-buffer capacity: a scan may need this read to release
            // existing buffers. A finite, explicit refusal avoids that dependency deadlock.
            let lease = budget.reserve(request, charge)?;
            let mut pending = PendingAssembly {
                buffer: reader.allocator.with_capacity_aligned::<u8>(request.length, request.alignment),
                lease,
            };
            let mut completed = 0usize;
            while completed < request.length {
                let opts = &reader.owner.0;
                let mut group_bytes = 0usize;
                let mut count = 0usize;
                while count < opts.max_batch_ranges as usize && completed + group_bytes < request.length {
                    let length = step.min(request.length - completed - group_bytes);
                    if length > opts.max_inflight_bytes as usize - group_bytes { break; }
                    group_bytes += length;
                    count += 1;
                }
                let callbacks = Arc::clone(&reader.callbacks).acquire_owned().await
                    .map_err(|err| vortex_err!("host assembly callback admission closed: {err}"))?;
                let bytes = Arc::clone(&reader.bytes).acquire_many_owned(u32::try_from(group_bytes)?).await
                    .map_err(|err| vortex_err!("host assembly byte admission closed: {err}"))?;
                let owner = Arc::clone(&reader.owner);
                // The blocking job owns both the writable storage and its lifetime lease.
                // Dropping this future drains an already-started call; no later group starts.
                pending = reader.handle.spawn_blocking(move || {
                    let _permits = (callbacks, bytes);
                    let mut ranges = Vec::with_capacity(count);
                    let mut cursor = completed;
                    for _ in 0..count {
                        let length = step.min(request.length - cursor);
                        // SAFETY: the validated logical allocation covers this fragment, and
                        // every nonfinal step preserves the requested destination alignment.
                        let destination = unsafe { pending.buffer.as_mut_ptr().add(cursor) };
                        ranges.push(vx_host_read_range {
                            offset: request.offset + cursor as u64,
                            destination, length, bytes_read: 0,
                        });
                        cursor += length;
                    }
                    let callback = owner.0.read_ranges.ok_or_else(|| vortex_err!("missing read callback"))?;
                    let mut error = [0u8; 1024];
                    // SAFETY: all destinations, descriptors, error storage and the callback
                    // context remain owned by this job until the synchronous call drains.
                    let status = unsafe { callback(owner.0.context, ranges.as_mut_ptr(), ranges.len(), error.as_mut_ptr().cast(), error.len()) };
                    if status != 0 {
                        let end = error.iter().position(|&b| b == 0).unwrap_or(error.len());
                        return Err(io::Error::other(format!(
                            "host assembly callback failed ({status}): logical offset={} length={}, fragment group offset={} length={}: {}",
                            request.offset, request.length, request.offset + completed as u64, group_bytes,
                            String::from_utf8_lossy(&error[..end]),
                        )).into());
                    }
                    let mut cursor = completed;
                    for range in &ranges {
                        let length = step.min(request.length - cursor);
                        // SAFETY: cursor is inside the same still-live validated allocation.
                        let destination = unsafe { pending.buffer.as_mut_ptr().add(cursor) };
                        if range.bytes_read != length || range.length != length || range.offset != request.offset + cursor as u64 || range.destination != destination {
                            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!(
                                "host assembly did not complete the exact requested fragment: logical offset={} length={}, fragment offset={} length={}",
                                request.offset, request.length, request.offset + cursor as u64, length,
                            )).into());
                        }
                        cursor += length;
                    }
                    Ok::<_, VortexError>(pending)
                }).await?;
                completed += group_bytes;
            }
            // SAFETY: every fragment succeeded and initialized its exact destination. Empty
            // requests have no bytes to initialize and need neither callback nor lease.
            unsafe { pending.buffer.set_len(request.length) };
            let owner = AssemblyOwner { buffer: pending.buffer.freeze(), _lease: pending.lease };
            let bytes = Bytes::from_owner(owner);
            Ok(BufferHandle::new_host(ByteBuffer::from_bytes_aligned(bytes, request.alignment)))
        }.boxed()
    }
}
