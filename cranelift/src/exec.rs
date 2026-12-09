//! Executable memory for a loaded [`crate::image::Image`]: one mapping, written while it is
//! writable and then made read-only and executable, so no page is ever writable and executable
//! at once
//!
//! - Apple Silicon maps the image with `MAP_JIT`, writes it with the calling thread's write
//!   protection lifted (`pthread_jit_write_protect_np`) and invalidates the instruction cache
//!   (`sys_icache_invalidate`); a process the system refuses `MAP_JIT` (a hardened runtime
//!   without the JIT entitlement) falls back to the path below
//! - other Unix hosts map the image read-write and `mprotect` it read-execute, flushing the
//!   instruction cache on aarch64
//! - Windows reserves it read-write with `VirtualAlloc` and `VirtualProtect`s it
//!   execute-read, then `FlushInstructionCache`s it

use std::io;

/// A read-only, executable copy of an image, unmapped when dropped
pub(crate) struct ExecMem {
    ptr: *mut u8,
    /// The mapping's length, whole pages
    len: usize,
}

// SAFETY: the mapping is immutable once `ExecMem::new` returns, and only unmapped on drop
unsafe impl Send for ExecMem {}
unsafe impl Sync for ExecMem {}

impl ExecMem {
    /// Maps `bytes` executable, letting `patch` fix up the writable copy first; the mapping is
    /// page-aligned, which the image's page-relative addressing relies on
    pub(crate) fn new(bytes: &[u8], patch: impl FnOnce(&mut [u8])) -> io::Result<Self> {
        let len = bytes.len().max(1).next_multiple_of(page_size());
        let mem = sys::map(bytes, len, patch)?;
        Ok(ExecMem { ptr: mem, len })
    }

    /// The first byte of the image
    pub(crate) fn base(&self) -> *const u8 {
        self.ptr
    }
}

/// Whether this process may map code executable, which a sandbox or a hardened system can
/// refuse: one page mapped as an image is, once per process
pub fn probe() -> Result<(), String> {
    static OK: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    OK.get_or_init(|| {
        ExecMem::new(&[0u8; 16], |_| {})
            .map(drop)
            .map_err(|e| e.to_string())
    })
    .clone()
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` are the mapping `new` made, which nothing reaches once its
        // owner drops
        unsafe { sys::unmap(self.ptr, self.len) };
    }
}

/// Unmaps a fresh mapping if `sys::map` returns an error or unwinds before handing it off
#[cfg(any(unix, windows))]
struct UnmapGuard {
    ptr: *mut u8,
    len: usize,
}

#[cfg(any(unix, windows))]
impl UnmapGuard {
    fn into_raw(self) -> *mut u8 {
        let ptr = self.ptr;
        std::mem::forget(self);
        ptr
    }
}

#[cfg(any(unix, windows))]
impl Drop for UnmapGuard {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` are the fresh mapping `sys::map` owns until `into_raw`
        unsafe { sys::unmap(self.ptr, self.len) };
    }
}

fn page_size() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static PAGE: AtomicUsize = AtomicUsize::new(0);
    match PAGE.load(Ordering::Relaxed) {
        0 => {
            let p = sys::page_size().max(4096);
            PAGE.store(p, Ordering::Relaxed);
            p
        }
        p => p,
    }
}

#[cfg(unix)]
mod sys {
    use std::io;

    pub(super) fn page_size() -> usize {
        // SAFETY: sysconf has no preconditions
        let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(p).unwrap_or(4096)
    }

    pub(super) fn map(
        bytes: &[u8],
        len: usize,
        patch: impl FnOnce(&mut [u8]),
    ) -> io::Result<*mut u8> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(p) = apple::map_jit(len) {
            let guard = super::UnmapGuard { ptr: p, len };
            {
                let _wp = apple::JitWriteGuard::unlock();
                // SAFETY: `p` is a fresh writable-executable mapping of `len >= bytes.len()` bytes,
                // which this thread may write until `_wp` drops and restores the protection
                let dst = unsafe { std::slice::from_raw_parts_mut(p, bytes.len()) };
                dst.copy_from_slice(bytes);
                patch(dst);
            }
            flush_icache(p, len);
            return Ok(guard.into_raw());
        }
        // SAFETY: an anonymous private mapping has no preconditions
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let guard = super::UnmapGuard {
            ptr: p.cast::<u8>(),
            len,
        };
        // SAFETY: `guard.ptr` is a fresh writable mapping of `len >= bytes.len()` bytes
        let dst = unsafe { std::slice::from_raw_parts_mut(guard.ptr, bytes.len()) };
        dst.copy_from_slice(bytes);
        patch(dst);
        // SAFETY: `guard.ptr` and `len` are the mapping above
        if unsafe { libc::mprotect(guard.ptr.cast(), len, libc::PROT_READ | libc::PROT_EXEC) } != 0
        {
            let e = io::Error::last_os_error();
            return Err(e);
        }
        flush_icache(guard.ptr, len);
        Ok(guard.into_raw())
    }

    /// Makes the instruction side see what was written at `p`
    fn flush_icache(p: *mut u8, len: usize) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: `p` and `len` are a mapping of this process
        unsafe {
            apple::sys_icache_invalidate(p.cast(), len)
        };
        #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
        super::aarch64::flush_icache(p as usize, p as usize + len);
        // x86_64 keeps its caches coherent
        #[cfg(not(target_arch = "aarch64"))]
        let _ = (p, len);
    }

    /// # Safety
    /// `p` and `len` are a mapping `map` made, which nothing uses any more
    pub(super) unsafe fn unmap(p: *mut u8, len: usize) {
        // SAFETY: the caller's contract
        unsafe { libc::munmap(p.cast(), len) };
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    mod apple {
        unsafe extern "C" {
            pub(super) fn sys_icache_invalidate(start: *mut std::ffi::c_void, len: usize);
        }

        /// Restores this thread's Apple Silicon JIT write protection on return or unwind
        pub(super) struct JitWriteGuard;

        impl JitWriteGuard {
            pub(super) fn unlock() -> Self {
                // SAFETY: lifts JIT write protection for this thread until the guard drops
                unsafe { libc::pthread_jit_write_protect_np(0) };
                Self
            }
        }

        impl Drop for JitWriteGuard {
            fn drop(&mut self) {
                // SAFETY: restores JIT write protection for this thread
                unsafe { libc::pthread_jit_write_protect_np(1) };
            }
        }

        /// A writable-executable `MAP_JIT` mapping, or None where the system refuses one
        pub(super) fn map_jit(len: usize) -> Option<*mut u8> {
            // SAFETY: an anonymous private mapping has no preconditions
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            (p != libc::MAP_FAILED).then_some(p.cast())
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::io;

    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    pub(super) fn page_size() -> usize {
        // SAFETY: GetSystemInfo only writes the struct it is given
        let info = unsafe {
            let mut info: SYSTEM_INFO = std::mem::zeroed();
            GetSystemInfo(&mut info);
            info
        };
        info.dwPageSize as usize
    }

    pub(super) fn map(
        bytes: &[u8],
        len: usize,
        patch: impl FnOnce(&mut [u8]),
    ) -> io::Result<*mut u8> {
        // SAFETY: a fresh allocation has no preconditions
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if p.is_null() {
            return Err(io::Error::last_os_error());
        }
        let guard = super::UnmapGuard {
            ptr: p.cast::<u8>(),
            len,
        };
        // SAFETY: `guard.ptr` is a fresh writable allocation of `len >= bytes.len()` bytes
        let dst = unsafe { std::slice::from_raw_parts_mut(guard.ptr, bytes.len()) };
        dst.copy_from_slice(bytes);
        patch(dst);
        let mut old = 0;
        // SAFETY: `guard.ptr` and `len` are the allocation above
        let ok = unsafe { VirtualProtect(guard.ptr.cast(), len, PAGE_EXECUTE_READ, &mut old) };
        if ok == 0 {
            let e = io::Error::last_os_error();
            return Err(e);
        }
        // SAFETY: the range is this process's own allocation
        unsafe { FlushInstructionCache(GetCurrentProcess(), guard.ptr.cast(), len) };
        Ok(guard.into_raw())
    }

    /// # Safety
    /// `p` is an allocation `map` made, which nothing uses any more
    pub(super) unsafe fn unmap(p: *mut u8, _len: usize) {
        // SAFETY: the caller's contract
        unsafe { VirtualFree(p.cast(), 0, MEM_RELEASE) };
    }
}

#[cfg(not(any(unix, windows)))]
mod sys {
    use std::io;

    pub(super) fn page_size() -> usize {
        4096
    }

    pub(super) fn map(_: &[u8], _: usize, _: impl FnOnce(&mut [u8])) -> io::Result<*mut u8> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "this platform maps no executable memory",
        ))
    }

    pub(super) unsafe fn unmap(_: *mut u8, _: usize) {}
}

/// The instruction cache maintenance aarch64 needs after writing code through the data side,
/// where the system offers no call for it
#[cfg(all(unix, target_arch = "aarch64", not(target_os = "macos")))]
mod aarch64 {
    use std::arch::asm;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Cleans `start..end` to the point of unification and invalidates the instruction cache
    /// over it, then has every core of the process discard instructions it fetched early
    pub(super) fn flush_icache(start: usize, end: usize) {
        static CTR: AtomicU64 = AtomicU64::new(0);
        let mut ctr = CTR.load(Ordering::Relaxed);
        if ctr == 0 {
            // SAFETY: CTR_EL0 is readable from user space on every aarch64 Unix
            unsafe {
                asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags))
            };
            CTR.store(ctr, Ordering::Relaxed);
        }
        let (start, end) = (start as u64, end as u64);
        // IDC and DIC: the hardware keeps the caches coherent itself
        let (idc, dic) = (ctr & (1 << 28) != 0, ctr & (1 << 29) != 0);
        let dline = 4u64 << ((ctr >> 16) & 15);
        let iline = 4u64 << (ctr & 15);
        if !idc {
            for a in (start - start % dline..end).step_by(dline as usize) {
                // SAFETY: a cache maintenance operation on mapped memory
                unsafe { asm!("dc cvau, {}", in(reg) a, options(nostack, preserves_flags)) };
            }
        }
        // SAFETY: a barrier
        unsafe { asm!("dsb ish", options(nostack, preserves_flags)) };
        if !dic {
            for a in (start - start % iline..end).step_by(iline as usize) {
                // SAFETY: as above
                unsafe { asm!("ic ivau, {}", in(reg) a, options(nostack, preserves_flags)) };
            }
            // SAFETY: a barrier
            unsafe { asm!("dsb ish", options(nostack, preserves_flags)) };
        }
        // SAFETY: a barrier
        unsafe { asm!("isb", options(nostack, preserves_flags)) };
        #[cfg(any(target_os = "linux", target_os = "android"))]
        sync_cores();
    }

    /// Makes every thread of the process serialize its instruction stream, as one that already
    /// runs may call into the new code; best effort, as a kernel without the command leaves
    /// threads that have not run the mapping, the only ones there are when it is fresh, as they
    /// are
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn sync_cores() {
        const PRIVATE_EXPEDITED_SYNC_CORE: libc::c_long = 32;
        const REGISTER_PRIVATE_EXPEDITED_SYNC_CORE: libc::c_long = 64;
        let call = |cmd: libc::c_long| {
            // SAFETY: membarrier takes no pointers
            unsafe { libc::syscall(libc::SYS_membarrier, cmd, 0 as libc::c_long) == 0 }
        };
        if !call(PRIVATE_EXPEDITED_SYNC_CORE) {
            let _ = call(REGISTER_PRIVATE_EXPEDITED_SYNC_CORE) && call(PRIVATE_EXPEDITED_SYNC_CORE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ExecMem;

    #[cfg(target_arch = "aarch64")]
    const RET_42: [u8; 8] = [
        0x40, 0x05, 0x80, 0x52, // mov w0, #42
        0xc0, 0x03, 0x5f, 0xd6, // ret
    ];

    #[cfg(target_arch = "x86_64")]
    const RET_42: [u8; 6] = [
        0xb8, 42, 0, 0, 0,    // mov eax, 42
        0xc3, // ret
    ];

    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn patch_panic_restores_executable_mode_and_unmaps() {
        let good = ExecMem::new(&RET_42, |_| {}).expect("map executable memory");
        // SAFETY: `RET_42` is a self-contained `extern "C" fn() -> u32` returning 42
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(good.base()) };
        assert_eq!(f(), 42);

        let panicked = std::panic::catch_unwind(|| {
            let _ = ExecMem::new(&RET_42, |_| panic!("patch failed"));
        });
        assert!(panicked.is_err());

        // On Apple Silicon, failing to restore `pthread_jit_write_protect_np(1)` leaves
        // MAP_JIT pages writable and non-executable, faulting this call with SIGBUS
        assert_eq!(f(), 42);

        // Mapping and executing another image on the same thread must keep working
        let after = ExecMem::new(&RET_42, |_| {}).expect("map executable memory after unwind");
        // SAFETY: as above
        let g: extern "C" fn() -> u32 = unsafe { std::mem::transmute(after.base()) };
        assert_eq!(g(), 42);
    }
}
