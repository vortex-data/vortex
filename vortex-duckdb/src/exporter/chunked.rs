// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::arrays::ChunkedArray;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::error::VortexResult;

use crate::duckdb::SelectionVector;
use crate::duckdb::VectorRef;
use crate::exporter::ColumnExporter;
use crate::exporter::ConversionCache;
use crate::exporter::DictionaryParts;
use crate::exporter::canonical;
use crate::exporter::has_specialized_exporter;
use crate::exporter::new_array_exporter_with_flatten;

/// Exports a chunked array with one exporter per chunk.
///
/// A range inside one chunk goes to that chunk's exporter and keeps its encoding. A range that
/// crosses chunk boundaries is exported as follows:
///
/// - If every chunk in the range is a dictionary over the same values, the range becomes one
///   dictionary vector over those values, with no copy. DuckDB sees the same dictionary as for
///   the single-chunk ranges, so its dictionary caches still apply.
/// - Otherwise, the range is sliced and canonicalized, and exported as a flat vector. Joining
///   different dictionaries would give each range a new dictionary, which DuckDB cannot cache.
struct ChunkedExporter {
    array: ArrayRef,
    chunk_offsets: Vec<usize>,
    chunks: Vec<Box<dyn ColumnExporter>>,
}

/// The part of an export range that one chunk holds.
struct Piece {
    chunk_idx: usize,
    /// The first row of the piece in its chunk.
    chunk_offset: usize,
    /// The first row of the piece in the target vector.
    target_offset: usize,
    len: usize,
}

pub(crate) fn new_exporter_with_flatten(
    array: ChunkedArray,
    cache: &ConversionCache,
    ctx: &mut ExecutionCtx,
    flatten: bool,
) -> VortexResult<Box<dyn ColumnExporter>> {
    match array.nchunks() {
        0 => {
            return canonical::from_canonical(Canonical::empty(array.dtype()), cache, ctx);
        }
        1 => {
            return new_array_exporter_with_flatten(array.chunk(0).clone(), cache, ctx, flatten);
        }
        _ => {}
    }

    // If no chunk uses a specialized DuckDB exporter (e.g. every chunk is a compressed encoding
    // like OnPair, FSST, Zstd, or BitPacked that falls through to canonicalization), canonicalize
    // the chunked array once upfront. Otherwise, constructing per-chunk exporters and later
    // slicing `self.array` on a cross-chunk export would decompress every chunk twice.
    if !array
        .chunks()
        .iter()
        .any(|chunk| has_specialized_exporter(chunk, flatten))
    {
        return canonical::new_exporter(array.into_array(), cache, ctx);
    }

    let dtype = array.dtype().clone();
    let chunk_offsets = array.chunk_offset_values().to_vec();
    let mut chunks = Vec::with_capacity(array.nchunks());
    let mut retained_chunks = Vec::with_capacity(array.nchunks());
    let mut replaced_any = false;
    for chunk in array.chunks() {
        if has_specialized_exporter(&chunk, flatten) {
            chunks.push(new_array_exporter_with_flatten(
                chunk.clone(),
                cache,
                ctx,
                flatten,
            )?);
            retained_chunks.push(chunk);
        } else {
            // Canonicalize non-specialized chunks once and store the canonical chunk back in
            // `self.array` so cross-chunk slices do not decompress it a second time.
            let canonical = chunk.execute::<Canonical>(ctx)?;
            retained_chunks.push(canonical.clone().into_array());
            chunks.push(canonical::from_canonical(canonical, cache, ctx)?);
            replaced_any = true;
        }
    }

    let array = if replaced_any {
        // SAFETY: each canonicalized chunk preserves the original chunk's dtype and length.
        unsafe { ChunkedArray::new_unchecked(retained_chunks, dtype) }.into_array()
    } else {
        array.into_array()
    };

    Ok(Box::new(ChunkedExporter {
        array,
        chunk_offsets,
        chunks,
    }))
}

impl ChunkedExporter {
    fn chunk_index(&self, offset: usize) -> usize {
        self.chunk_offsets
            .partition_point(|&chunk_offset| chunk_offset <= offset)
            .saturating_sub(1)
    }

    /// The non-empty pieces of the range `offset..offset + len`, in row order.
    fn pieces(&self, offset: usize, len: usize) -> Vec<Piece> {
        let end = offset + len;
        let mut pieces = Vec::new();
        let mut position = offset;
        let mut chunk_idx = self.chunk_index(offset);

        while position < end {
            let chunk_start = self.chunk_offsets[chunk_idx];
            let piece_end = self.chunk_offsets[chunk_idx + 1].min(end);

            if piece_end > position {
                pieces.push(Piece {
                    chunk_idx,
                    chunk_offset: position - chunk_start,
                    target_offset: position - offset,
                    len: piece_end - position,
                });
            }

            position = piece_end;
            chunk_idx += 1;
        }

        pieces
    }

    /// Export `pieces` as one dictionary vector, or return `false` if the chunks are not all
    /// dictionaries over the same values.
    fn export_dictionary(
        &self,
        pieces: &[Piece],
        len: usize,
        vector: &mut VectorRef,
    ) -> VortexResult<bool> {
        let Some(dicts) = pieces
            .iter()
            .map(|piece| self.chunks[piece.chunk_idx].as_dictionary())
            .collect::<Option<Vec<&dyn DictionaryParts>>>()
        else {
            return Ok(false);
        };

        let first_key = dicts[0].values_key();
        if !dicts.iter().all(|dict| dict.values_key() == first_key) {
            return Ok(false);
        }

        let mut sel_vec = SelectionVector::with_capacity(len);
        // SAFETY: the selection vector has capacity for `len` entries, and the pieces write all
        // of them.
        let codes = unsafe { sel_vec.as_slice_mut(len) };
        for (piece, dict) in pieces.iter().zip(&dicts) {
            let target = piece.target_offset..piece.target_offset + piece.len;
            dict.write_codes(piece.chunk_offset, &mut codes[target])?;
        }

        vector.reuse_dictionary(dicts[0].values(), &sel_vec, len)?;
        Ok(true)
    }
}

impl ColumnExporter for ChunkedExporter {
    fn export(
        &self,
        offset: usize,
        len: usize,
        vector: &mut VectorRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if len == 0 {
            return Ok(());
        }

        let pieces = self.pieces(offset, len);
        if let [piece] = pieces.as_slice() {
            return self.chunks[piece.chunk_idx].export(piece.chunk_offset, len, vector, ctx);
        }

        if self.export_dictionary(&pieces, len, vector)? {
            return Ok(());
        }

        // Vortex joins canonical chunks without copying string data, so canonicalizing the range
        // costs less than exporting each chunk and copying it into the target. The sliced range
        // is a new array that the scan's cache cannot hold, so it gets its own cache.
        let range = self.array.slice(offset..offset + len)?;
        canonical::new_exporter(range, &ConversionCache::default(), ctx)?
            .export(0, len, vector, ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::hash::Hash;
    use std::hash::Hasher;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use vortex::array::ArrayRef;
    use vortex::array::ExecutionCtx;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::ChunkedArray;
    use vortex::array::arrays::DictArray;
    use vortex::array::arrays::ScalarFnArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::kernel::SupportsFn;
    use vortex::array::scalar_fn::Arity;
    use vortex::array::scalar_fn::ChildName;
    use vortex::array::scalar_fn::ExecutionArgs;
    use vortex::array::scalar_fn::ScalarFnId;
    use vortex::array::scalar_fn::ScalarFnVTable;
    use vortex::array::scalar_fn::ScalarFnVTableExt;
    use vortex::buffer::buffer;
    use vortex::dtype::DType;
    use vortex::error::VortexResult;
    use vortex::session::registry::CachedId;

    use crate::SESSION;
    use crate::duckdb::DataChunk;
    use crate::duckdb::LogicalType;
    use crate::exporter::ArrayExporter;
    use crate::exporter::ConversionCache;
    use crate::exporter::new_array_exporter;

    fn dict_chunks() -> VortexResult<ChunkedArray> {
        let values0 = VarBinViewArray::from_iter_str(["a", "b"]).into_array();
        let chunk0 = DictArray::try_new(buffer![0u8, 1].into_array(), values0)?.into_array();
        let dtype = chunk0.dtype().clone();

        let values1 = VarBinViewArray::from_iter_str(["c", "d", "e"]).into_array();
        let chunk1 = DictArray::try_new(buffer![0u8, 1, 2].into_array(), values1)?.into_array();

        ChunkedArray::try_new(vec![chunk0, chunk1], dtype)
    }

    /// The scan fills each DuckDB vector to its capacity, so a batch can cross chunk boundaries.
    /// The chunks have different dictionaries, so the batch is canonicalized.
    #[test]
    fn chunked_exporter_fills_batch_across_chunks() -> VortexResult<()> {
        let array = StructArray::from_fields(&[("field", dict_chunks()?.into_array())])?;
        let mut exporter = ArrayExporter::try_new(
            &array,
            &ConversionCache::default(),
            SESSION.create_execution_ctx(),
        )?;
        let mut chunk = DataChunk::new([LogicalType::varchar()]);

        assert!(exporter.export(&mut chunk, None)?);
        assert_eq!(
            String::try_from(&*chunk)?,
            r#"Chunk - [1 Columns]
- FLAT VARCHAR: 5 = [ a, b, c, d, e]
"#
        );

        assert!(!exporter.export(&mut chunk, None)?);
        Ok(())
    }

    /// A range inside one chunk keeps the encoding of that chunk.
    #[test]
    fn chunked_exporter_keeps_encoding_inside_chunk() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let exporter = new_array_exporter(
            dict_chunks()?.into_array(),
            &ConversionCache::default(),
            &mut ctx,
        )?;
        let mut chunk = DataChunk::new([LogicalType::varchar()]);

        exporter.export(2, 3, chunk.get_vector_mut(0), &mut ctx)?;
        chunk.set_len(3);

        assert_eq!(
            String::try_from(&*chunk)?,
            r#"Chunk - [1 Columns]
- DICTIONARY VARCHAR: 3 = [ c, d, e]
"#
        );
        Ok(())
    }

    /// Chunks over the same values export a range across them as one dictionary over those values.
    ///
    /// Each chunk has at least as many codes as values. A chunk with fewer codes than values is
    /// exported as plain values, not as a dictionary.
    #[test]
    fn chunked_exporter_shares_dictionary_across_chunks() -> VortexResult<()> {
        let values = VarBinViewArray::from_iter_str(["x", "y", "z"]).into_array();
        let chunk0 =
            DictArray::try_new(buffer![2u8, 0, 1].into_array(), values.clone())?.into_array();
        let chunk1 = DictArray::try_new(buffer![1u8, 2, 0].into_array(), values)?.into_array();
        let dtype = chunk0.dtype().clone();
        let array = ChunkedArray::try_new(vec![chunk0, chunk1], dtype)?.into_array();

        let mut ctx = SESSION.create_execution_ctx();
        let exporter = new_array_exporter(array, &ConversionCache::default(), &mut ctx)?;
        let mut chunk = DataChunk::new([LogicalType::varchar()]);

        exporter.export(1, 4, chunk.get_vector_mut(0), &mut ctx)?;
        chunk.set_len(4);

        assert_eq!(
            String::try_from(&*chunk)?,
            r#"Chunk - [1 Columns]
- DICTIONARY VARCHAR: 4 = [ x, y, y, z]
"#
        );
        Ok(())
    }

    /// A range across chunks with different dictionaries is canonicalized and exported as a flat
    /// vector.
    #[test]
    fn chunked_exporter_exports_range_across_chunks() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let exporter = new_array_exporter(
            dict_chunks()?.into_array(),
            &ConversionCache::default(),
            &mut ctx,
        )?;
        let mut chunk = DataChunk::new([LogicalType::varchar()]);

        exporter.export(1, 3, chunk.get_vector_mut(0), &mut ctx)?;
        chunk.set_len(3);

        assert_eq!(
            String::try_from(&*chunk)?,
            r#"Chunk - [1 Columns]
- FLAT VARCHAR: 3 = [ b, c, d]
"#
        );
        Ok(())
    }

    /// Identity scalar function that counts how many times it is executed.
    #[derive(Clone)]
    struct CountExec;

    #[derive(Clone, Debug)]
    struct Counter(Arc<AtomicUsize>);

    impl PartialEq for Counter {
        fn eq(&self, other: &Self) -> bool {
            Arc::ptr_eq(&self.0, &other.0)
        }
    }

    impl Eq for Counter {}

    impl Hash for Counter {
        fn hash<H: Hasher>(&self, state: &mut H) {
            Arc::as_ptr(&self.0).hash(state);
        }
    }

    impl fmt::Display for Counter {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "counter")
        }
    }

    impl ScalarFnVTable for CountExec {
        type Options = Counter;

        fn id(&self) -> ScalarFnId {
            static ID: CachedId = CachedId::new("test.duckdb_count_exec");
            *ID
        }

        fn arity(&self, _options: &Self::Options) -> Arity {
            Arity::Exact(1)
        }

        fn child_name(&self, _options: &Self::Options, _child_idx: usize) -> ChildName {
            ChildName::from("input")
        }

        fn return_dtype(&self, _options: &Self::Options, args: &[DType]) -> VortexResult<DType> {
            Ok(args[0].clone())
        }

        fn supports(
            &self,
            _supports: SupportsFn<'_>,
            _options: &Self::Options,
            _args: &[DType],
        ) -> bool {
            true
        }

        fn execute(
            &self,
            counter: &Self::Options,
            args: &dyn ExecutionArgs,
            _ctx: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            counter.0.fetch_add(1, Ordering::Relaxed);
            args.get(0)
        }
    }

    fn counted_strings(values: &[&str], counter: &Arc<AtomicUsize>) -> VortexResult<ArrayRef> {
        let inner = VarBinViewArray::from_iter_str(values.iter().copied()).into_array();
        Ok(
            ScalarFnArray::try_new(CountExec.bind(Counter(Arc::clone(counter))), vec![inner])?
                .into_array(),
        )
    }

    /// Exporting a cross-chunk range of non-specialized chunks (such as compressed string chunks)
    /// must execute each chunk once, not once during setup and again during export.
    #[test]
    fn chunked_exporter_does_not_reexecute_non_specialized_chunks() -> VortexResult<()> {
        let counter = Arc::new(AtomicUsize::new(0));
        let chunk0 = counted_strings(&["a", "b"], &counter)?;
        let chunk1 = counted_strings(&["c", "d", "e"], &counter)?;
        let dtype = chunk0.dtype().clone();
        let array = ChunkedArray::try_new(vec![chunk0, chunk1], dtype)?.into_array();

        let mut ctx = SESSION.create_execution_ctx();
        let exporter = new_array_exporter(array, &ConversionCache::default(), &mut ctx)?;
        let mut chunk = DataChunk::new([LogicalType::varchar()]);

        exporter.export(0, 5, chunk.get_vector_mut(0), &mut ctx)?;
        chunk.set_len(5);

        assert_eq!(counter.load(Ordering::Relaxed), 2);
        assert_eq!(
            String::try_from(&*chunk)?,
            r#"Chunk - [1 Columns]
- FLAT VARCHAR: 5 = [ a, b, c, d, e]
"#
        );
        Ok(())
    }

    /// Mixed specialized and non-specialized chunks keep dictionary export inside the dictionary
    /// chunk while canonicalizing the non-specialized chunk only once across a boundary.
    #[test]
    fn chunked_exporter_does_not_reexecute_mixed_chunks() -> VortexResult<()> {
        let counter = Arc::new(AtomicUsize::new(0));
        let values0 = VarBinViewArray::from_iter_str(["a", "b"]).into_array();
        let chunk0 = DictArray::try_new(buffer![0u8, 1].into_array(), values0)?.into_array();
        let chunk1 = counted_strings(&["c", "d", "e"], &counter)?;
        let dtype = chunk0.dtype().clone();
        let array = ChunkedArray::try_new(vec![chunk0, chunk1], dtype)?.into_array();

        let mut ctx = SESSION.create_execution_ctx();
        let exporter = new_array_exporter(array, &ConversionCache::default(), &mut ctx)?;

        let mut dict_chunk = DataChunk::new([LogicalType::varchar()]);
        exporter.export(0, 2, dict_chunk.get_vector_mut(0), &mut ctx)?;
        dict_chunk.set_len(2);
        assert_eq!(
            String::try_from(&*dict_chunk)?,
            r#"Chunk - [1 Columns]
- DICTIONARY VARCHAR: 2 = [ a, b]
"#
        );

        let mut cross_chunk = DataChunk::new([LogicalType::varchar()]);
        exporter.export(1, 3, cross_chunk.get_vector_mut(0), &mut ctx)?;
        cross_chunk.set_len(3);
        assert_eq!(counter.load(Ordering::Relaxed), 1);
        assert_eq!(
            String::try_from(&*cross_chunk)?,
            r#"Chunk - [1 Columns]
- FLAT VARCHAR: 3 = [ b, c, d]
"#
        );
        Ok(())
    }
}
