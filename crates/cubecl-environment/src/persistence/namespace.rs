use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ops::Range;

use super::EntryKeeper;

/// Where a [`Store`](super::Store)'s entries live inside an environment: a
/// `/`-separated location such as
/// `autotune/0.11.0/layout-v1/cuda_ptx-sm89_NVIDIA-L4_par58/matmul`.
///
/// The middle segment is this build's version, and the constructors inject it
/// unconditionally: it is what makes entries written by one cubecl invisible
/// to another, so a bundle built elsewhere can't be read as if it matched.
/// The [`From`] impls are the escape hatch that skips versioning, for callers
/// addressing a namespace another build wrote, or one of their own naming.
///
/// It also reaches the active environment's entries by namespace, beneath any
/// [`Store`](super::Store): listing them, deleting a range of them, writing them raw.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Namespace {
    full: String,
}

/// The name used when none is given.
const DEFAULT_NAME: &str = "cubecl";

impl Namespace {
    /// The namespace for `path` under the default name:
    /// `cubecl/<version>/<path>`.
    pub fn new<P: AsRef<str>>(path: P) -> Self {
        Self::scoped(DEFAULT_NAME, path)
    }

    /// The namespace for `path` under `name`: `<name>/<version>/<path>`.
    pub fn scoped<N: AsRef<str>, P: AsRef<str>>(name: N, path: P) -> Self {
        let version = env!("CARGO_PKG_VERSION");
        let name = name.as_ref();
        let path = path.as_ref().trim_matches('/');

        Self {
            full: alloc::format!("{name}/{version}/{path}"),
        }
    }

    /// The full `/`-separated namespace.
    pub fn as_str(&self) -> &str {
        &self.full
    }

    /// The keeper of this namespace's entries in the active environment: its database's,
    /// or, when that can't be opened, memory scoped to the environment, which is logged.
    pub fn open_keeper(&self) -> Box<dyn EntryKeeper> {
        super::active::open(self)
    }

    /// Every namespace the active environment holds durably: none without a durable
    /// backend, since memory does not outlive the process that wrote it.
    pub fn durable_names() -> Vec<String> {
        super::active::durable_names()
    }

    /// Deletes every namespace in `namespaces`, compared as bytes, that the active
    /// environment holds, durably and in the memory a database that failed to open falls
    /// back to.
    pub fn purge_range(namespaces: Range<&str>) {
        super::active::purge_range(namespaces);
    }
}

/// Verbatim, with no version segment injected.
impl From<String> for Namespace {
    fn from(full: String) -> Self {
        Self { full }
    }
}

/// Verbatim, with no version segment injected.
impl From<&str> for Namespace {
    fn from(full: &str) -> Self {
        full.to_string().into()
    }
}

impl core::fmt::Display for Namespace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.full)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_inject_the_version() {
        let version = env!("CARGO_PKG_VERSION");

        assert_eq!(
            Namespace::new("/device0/matmul/").as_str(),
            alloc::format!("cubecl/{version}/device0/matmul")
        );
        assert_eq!(
            Namespace::scoped("autotune", "cuda-0/matmul").as_str(),
            alloc::format!("autotune/{version}/cuda-0/matmul")
        );
    }

    #[test]
    fn from_is_verbatim() {
        assert_eq!(Namespace::from("bench/ns").as_str(), "bench/ns");
    }
}
