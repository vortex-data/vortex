// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::hash::BuildHasher;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

use parking_lot::Mutex;
use rustc_hash::FxBuildHasher;
use vortex_error::VortexExpect;

/// How many strings are interned in a single block.
/// Once a block is full, a new block is allocated.
const CAPACITY: u32 = 512;
/// Interned string's hash remainder may collide with another string.
/// Use open addressing with SLOTS slots.
const SLOTS: usize = CAPACITY as usize * 2;

type Owned = Cow<'static, str>;
pub(crate) struct StringInterner {
    slots: [AtomicU32; SLOTS],
    strings: [OnceLock<Owned>; CAPACITY as usize],
    len: Mutex<u32>,
    next: OnceLock<Box<StringInterner>>,
}

impl StringInterner {
    pub(crate) const fn new() -> Self {
        Self {
            slots: [const { AtomicU32::new(0) }; SLOTS],
            strings: [const { OnceLock::new() }; CAPACITY as usize],
            len: Mutex::new(0),
            next: OnceLock::new(),
        }
    }

    /// Return string's index if string was present or insert a string and
    /// return its index.
    #[inline]
    pub(crate) fn intern(&'static self, s: &str, owned: impl FnOnce() -> Owned) -> u32 {
        let hash = FxBuildHasher.hash_one(s) % SLOTS as u64;
        let start = usize::try_from(hash).vortex_expect("hash is usize");
        match self.search(start, s) {
            Ok(index) => index,
            Err(slot) => self.insert(slot, s, owned),
        }
    }

    /// Get string at index.
    /// Panics if string at "index" is not initialized
    #[inline]
    pub(crate) fn get(&'static self, mut index: u32) -> &'static str {
        let mut next = self;
        while index >= CAPACITY {
            next = next.next.get().vortex_expect("block is initialized");
            index -= CAPACITY;
        }
        next.strings[index as usize]
            .get()
            .vortex_expect("string is initialized")
    }

    #[inline]
    fn search(&'static self, start: usize, s: &str) -> Result<u32, usize> {
        let mut slot = start;
        loop {
            let Some(index) = self.slots[slot].load(Ordering::Acquire).checked_sub(1) else {
                return Err(slot);
            };
            if self.get(index) == s {
                return Ok(index);
            }
            slot = (slot + 1) % SLOTS;
        }
    }

    #[cold]
    fn insert(&'static self, position: usize, s: &str, owned: impl FnOnce() -> Owned) -> u32 {
        if let Some(next) = self.next.get() {
            return match self.search(position, s) {
                Ok(index) => index,
                // This will work incorrectly when index reaches 2^32
                Err(_) => CAPACITY + next.intern(s, owned),
            };
        }

        let mut len = self.len.lock();
        let slot = match self.search(position, s) {
            Ok(index) => return index,
            Err(slot) => slot,
        };

        if *len == CAPACITY {
            let next = self.next.get_or_init(|| Box::new(Self::new()));
            drop(len);
            return CAPACITY + next.intern(s, owned);
        }

        let index = *len;
        self.strings[index as usize].get_or_init(owned);
        self.slots[slot].store(index + 1, Ordering::Release);
        *len += 1;
        index
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Barrier;
    use std::thread;

    use super::CAPACITY;
    use super::StringInterner;

    fn intern(interner: &'static StringInterner, s: &str) -> u32 {
        interner.intern(s, || Cow::Owned(s.to_string()))
    }

    #[test]
    fn capacity_overflow() {
        static INTERNER: StringInterner = StringInterner::new();
        let strings: Vec<String> = (0..3 * CAPACITY + 200)
            .map(|i| format!("vortex.test.{i}"))
            .collect();
        for _ in 0..2 {
            for (index, s) in strings.iter().enumerate() {
                let id = intern(&INTERNER, s);
                assert_eq!(id as usize, index);
                assert_eq!(INTERNER.get(id), s);
            }
        }
    }

    #[test]
    fn long_keys() {
        static INTERNER: StringInterner = StringInterner::new();
        let cases = [
            String::new(),
            "\0".to_string(),
            "a".to_string(),
            "a\0".to_string(),
            "x".repeat(64),
            "x".repeat(65),
            "x".repeat(4096),
        ];
        for (index, s) in cases.iter().enumerate() {
            let id = intern(&INTERNER, s);
            assert_eq!(id as usize, index);
            assert_eq!(INTERNER.get(id), s);
            assert_eq!(intern(&INTERNER, s), id);
        }
    }

    fn run_threads<T: Send>(threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let start = Barrier::new(threads);
        thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|thread| {
                    let (start, f) = (&start, &f);
                    scope.spawn(move || {
                        start.wait();
                        f(thread)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or_else(|_| unreachable!()))
                .collect()
        })
    }

    #[test]
    fn concurrent_insert() {
        static INTERNER: StringInterner = StringInterner::new();
        let strings: Vec<String> = (0..CAPACITY + 200)
            .map(|i| format!("vortex.test.concurrent.{i}"))
            .collect();

        let results = run_threads(8, |_| {
            strings
                .iter()
                .map(|s| intern(&INTERNER, s))
                .collect::<Vec<_>>()
        });

        for ids in &results {
            assert_eq!(ids, &results[0]);
        }
        for (s, id) in strings.iter().zip(&results[0]) {
            assert_eq!(INTERNER.get(*id), s);
        }
    }
}
