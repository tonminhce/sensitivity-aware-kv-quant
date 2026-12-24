//! Process allocator that reuses large blocks (`#![allow(unsafe_code)]`).
//!
//! The forward pass allocates and frees many multi-megabyte tensors. The system allocator
//! returns such blocks to the operating system at once, so every new tensor pays one page
//! fault per 4 KiB on the thread that first writes to it. [`RecyclingAllocator`] keeps a
//! bounded number of freed blocks for the next request of a similar size. It changes no
//! numerical result: zeroed requests are still zeroed.

#![allow(unsafe_code)]
// Free-list links are read and written through blocks that are 64-byte aligned.
#![allow(clippy::cast_ptr_alignment)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Smallest block that is kept (`128 KiB`).
const MIN_LOG2: usize = 17;
/// Blocks of `2^MAX_LOG2` bytes (`64 MiB`) or more go straight to the system allocator.
const MAX_LOG2: usize = 26;
/// Size classes per power of two, so a block is at most 25% larger than requested.
const STEPS: usize = 4;
const CLASSES: usize = (MAX_LOG2 - MIN_LOG2) * STEPS;
/// Upper bound on the bytes held in free lists.
const MAX_CACHED_BYTES: usize = 512 << 20;
/// Largest alignment served from the free lists.
const BLOCK_ALIGN: usize = 64;

/// Address of the first free block of a class (`0` if empty). Each free block stores the
/// address of the next one in its first bytes.
type FreeList = Mutex<usize>;

/// Global allocator that caches freed blocks between 128 KiB and 64 MiB.
#[derive(Debug)]
pub struct RecyclingAllocator {
    lists: [FreeList; CLASSES],
    cached: AtomicUsize,
}

impl Default for RecyclingAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// Class index and block size for a request, or `None` if it is not cached.
const fn size_class(layout: Layout) -> Option<(usize, usize)> {
    let size = layout.size();
    if size < (1 << MIN_LOG2) || size > (1 << MAX_LOG2) || layout.align() > BLOCK_ALIGN {
        return None;
    }
    // `size - 1` lies in `[2^log, 2^(log + 1))`; split that range into `STEPS` classes.
    let log = (size - 1).ilog2() as usize;
    if log < MIN_LOG2 {
        return Some((0, (1 << MIN_LOG2) + (1 << MIN_LOG2) / STEPS));
    }
    let step = (1_usize << log) / STEPS;
    let k = (size - 1 - (1 << log)) / step;
    Some(((log - MIN_LOG2) * STEPS + k, (1 << log) + (k + 1) * step))
}

const fn block_layout(bytes: usize) -> Layout {
    match Layout::from_size_align(bytes, BLOCK_ALIGN) {
        Ok(layout) => layout,
        Err(_) => panic!("invalid block layout"),
    }
}

impl RecyclingAllocator {
    /// Creates an allocator with empty free lists.
    pub const fn new() -> Self {
        Self {
            lists: [const { Mutex::new(0) }; CLASSES],
            cached: AtomicUsize::new(0),
        }
    }

    fn list(&self, class: usize) -> MutexGuard<'_, usize> {
        self.lists[class]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn pop(&self, class: usize, bytes: usize) -> Option<*mut u8> {
        let mut head = self.list(class);
        if *head == 0 {
            return None;
        }
        let block = std::ptr::with_exposed_provenance_mut::<u8>(*head);
        // SAFETY: a non-zero head is a block that `push` stored, at least 128 KiB long,
        // aligned to 64 bytes, and owned by this list.
        *head = unsafe { block.cast::<usize>().read() };
        self.cached.fetch_sub(bytes, Ordering::Relaxed);
        Some(block)
    }

    /// Stores a freed block, or returns `false` when the cache is full.
    fn push(&self, class: usize, bytes: usize, block: *mut u8) -> bool {
        if self.cached.fetch_add(bytes, Ordering::Relaxed) + bytes > MAX_CACHED_BYTES {
            self.cached.fetch_sub(bytes, Ordering::Relaxed);
            return false;
        }
        let mut head = self.list(class);
        // SAFETY: the caller gives up a live block of `bytes` bytes aligned to 64 bytes.
        unsafe { block.cast::<usize>().write(*head) };
        *head = block.expose_provenance();
        true
    }
}

// SAFETY: every block comes from `System` with a layout that depends only on the requested
// layout, so `dealloc` always rebuilds the layout used by `alloc`. A block is in at most one
// free list and leaves it before it is returned to a caller.
unsafe impl GlobalAlloc for RecyclingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some((class, bytes)) = size_class(layout) else {
            // SAFETY: forwarded unchanged.
            return unsafe { System.alloc(layout) };
        };
        self.pop(class, bytes)
            // SAFETY: `block_layout(bytes)` has a non-zero size.
            .unwrap_or_else(|| unsafe { System.alloc(block_layout(bytes)) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some((class, bytes)) = size_class(layout) else {
            // SAFETY: forwarded unchanged.
            return unsafe { System.alloc_zeroed(layout) };
        };
        if let Some(block) = self.pop(class, bytes) {
            // SAFETY: the block holds `bytes >= layout.size()` writable bytes.
            unsafe { block.write_bytes(0, layout.size()) };
            return block;
        }
        // SAFETY: `block_layout(bytes)` has a non-zero size.
        unsafe { System.alloc_zeroed(block_layout(bytes)) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let Some((class, bytes)) = size_class(layout) else {
            // SAFETY: forwarded unchanged.
            return unsafe { System.dealloc(ptr, layout) };
        };
        if !self.push(class, bytes, ptr) {
            // SAFETY: the block was allocated with `block_layout(bytes)`.
            unsafe { System.dealloc(ptr, block_layout(bytes)) };
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller guarantees that `new_size` is valid for this alignment.
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
        match (size_class(layout), size_class(new_layout)) {
            // SAFETY: neither layout is cached, so `ptr` came from `System` with `layout`.
            (None, None) => unsafe { System.realloc(ptr, layout, new_size) },
            (Some((old, _)), Some((new, _))) if old == new => ptr,
            // SAFETY: standard allocate, copy, free; the sizes bound the copy.
            _ => unsafe {
                let block = self.alloc(new_layout);
                if !block.is_null() {
                    std::ptr::copy_nonoverlapping(ptr, block, layout.size().min(new_size));
                    self.dealloc(ptr, layout);
                }
                block
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, 4).expect("layout")
    }

    #[test]
    fn classes_cover_requests_without_gaps() {
        let mut previous = (0, 0);
        for size in ((1 << MIN_LOG2)..=(1 << 21)).step_by(997).chain([
            1 << 21,
            (1 << 21) + 1,
            (1 << MAX_LOG2) - 1,
            1 << MAX_LOG2,
        ]) {
            let (class, bytes) = size_class(layout(size)).expect("cached size");
            assert!(class < CLASSES, "class {class} for {size}");
            assert!(
                bytes >= size && bytes <= size + size / 2,
                "{bytes} for {size}"
            );
            assert!(class > previous.0 || bytes == previous.1 || previous.1 == 0);
            previous = (class, bytes);
        }
        assert!(size_class(layout((1 << MIN_LOG2) - 1)).is_none());
        assert!(size_class(layout((1 << MAX_LOG2) + 1)).is_none());
    }

    #[test]
    fn blocks_are_reused_and_zeroed_again() {
        let heap = RecyclingAllocator::new();
        let size = layout(300_000);
        // SAFETY: each block is used within its layout and freed once.
        unsafe {
            let first = heap.alloc(size);
            first.write_bytes(0xAB, size.size());
            heap.dealloc(first, size);
            let second = heap.alloc_zeroed(size);
            assert_eq!(first, second, "the freed block is reused");
            assert!(
                std::slice::from_raw_parts(second, size.size())
                    .iter()
                    .all(|&b| b == 0)
            );
            second.write_bytes(7, size.size());
            let grown = heap.realloc(second, size, 1_000_000);
            assert!(
                std::slice::from_raw_parts(grown, size.size())
                    .iter()
                    .all(|&b| b == 7)
            );
            let small = heap.realloc(grown, layout(1_000_000), 1_000);
            assert!(
                std::slice::from_raw_parts(small, 1_000)
                    .iter()
                    .all(|&b| b == 7)
            );
            heap.dealloc(small, layout(1_000));
        }
    }

    #[test]
    fn concurrent_use_never_hands_out_a_block_twice() {
        let a = RecyclingAllocator::new();
        std::thread::scope(|scope| {
            for t in 0..8_u8 {
                let a = &a;
                scope.spawn(move || {
                    for i in 0..200_usize {
                        let l = layout(140_000 + (i % 5) * 60_000);
                        // SAFETY: the block is written and read within its layout, then freed.
                        unsafe {
                            let p = a.alloc(l);
                            p.write_bytes(t, l.size());
                            std::thread::yield_now();
                            let ok = std::slice::from_raw_parts(p, l.size())
                                .iter()
                                .all(|&b| b == t);
                            assert!(ok, "block shared between threads");
                            a.dealloc(p, l);
                        }
                    }
                });
            }
        });
    }
}
