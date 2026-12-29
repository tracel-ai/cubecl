use std::path::{Path, PathBuf};

use etcetera::BaseStrategy;

/// The directory under the user cache, or under the temporary directory, the cache lies in.
const CACHE_DIR_NAME: &str = "cubecl";

/// Cache location options.
#[derive(Default, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum CacheConfig {
    /// Stores cache in the current working directory.
    #[serde(rename = "local")]
    Local,

    /// Stores cache in the project's `target/environment` directory
    /// (default).
    #[default]
    #[serde(rename = "target")]
    Target,

    /// Stores cache in the system's user cache directory.
    #[serde(rename = "global")]
    Global,

    /// Stores cache under a user-specified directory. The environment
    /// database file is placed inside it, not at this path.
    #[serde(rename = "directory")]
    Directory(PathBuf),
}

impl CacheConfig {
    /// The root directory of the cache.
    ///
    /// # Guarantees
    ///
    /// - It never fails: a look-up that fails degrades to the user cache, then to the
    ///   temporary directory, and logs why. None of these look-ups is under the
    ///   application's control, and a cache root that can't be resolved must cost a
    ///   recompute, not abort the process. A root that turns out to be unwritable is
    ///   handled one level down, when the database is opened.
    pub fn root(&self) -> PathBuf {
        match self {
            Self::Local => local_root(),
            Self::Target => target_root(),
            // The cache directory, not the configuration directory: this is
            // regenerable data, and XDG says so. It also matches the `Target`
            // fallback, which uses the cache directory too.
            Self::Global => user_cache_dir(),
            Self::Directory(path_buf) => path_buf.clone(),
        }
    }
}

/// The current directory, or the user cache for a daemon or test harness whose current
/// directory was deleted.
fn local_root() -> PathBuf {
    std::env::current_dir()
        .inspect_err(no_current_directory)
        .unwrap_or_else(|_| user_cache_dir())
}

/// The `target/environment` directory of the workspace the current directory is in.
///
/// The *outermost* `Cargo.toml` above the current directory, not the first one found
/// walking up: a workspace member has its own manifest, but `target/` lives at the
/// workspace root, so stopping at the innermost manifest would scatter caches into
/// `member/target`.
fn target_root() -> PathBuf {
    let Ok(start) = std::env::current_dir().inspect_err(no_current_directory) else {
        return user_cache_dir();
    };
    // No `Cargo.toml` anywhere above the current directory: a bundled or installed
    // application (Tauri, a GUI app, a CLI installed through `cargo install`) running
    // outside a workspace. Joining `target` onto the current directory gave `/target`
    // when it was `/`, which most platforms refuse, failing the whole autotune pipeline;
    // the platform's user cache directory takes it instead.
    outermost_manifest_dir(&start).map_or_else(user_cache_dir, |root| {
        root.join("target").join("environment")
    })
}

/// The outermost directory holding a `Cargo.toml`, from `start` up.
fn outermost_manifest_dir(start: &Path) -> Option<&Path> {
    start
        .ancestors()
        .filter(|dir| matches!(std::fs::exists(dir.join("Cargo.toml")), Ok(true)))
        .last()
}

/// Logs that the current directory reads as `error`.
fn no_current_directory(error: &std::io::Error) {
    log::warn!("cubecl cache: no current directory ({error}); using the user cache");
}

/// The user cache directory, or a temporary one when the platform can't name
/// it — a systemd unit with no `HOME`, a distroless container.
fn user_cache_dir() -> PathBuf {
    etcetera::choose_base_strategy().map_or_else(temporary_cache_dir, |strategy| {
        strategy.cache_dir().join(CACHE_DIR_NAME)
    })
}

/// The cache directory under the temporary one, when no user cache directory is named,
/// as `error` says, which is logged.
fn temporary_cache_dir(error: etcetera::HomeDirError) -> PathBuf {
    log::warn!(
        "cubecl cache: no user cache directory ({error}); \
         falling back to the temporary directory"
    );
    std::env::temp_dir().join(CACHE_DIR_NAME)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_root_is_the_directory() {
        let directory = PathBuf::from("/cache/cubecl");
        assert_eq!(CacheConfig::Directory(directory.clone()).root(), directory);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_local_root_is_the_current_directory() {
        assert_eq!(
            CacheConfig::Local.root(),
            std::env::current_dir().expect("the test should run in a directory")
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_outermost_manifest_is_the_root() {
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let workspace =
            outermost_manifest_dir(crate_dir).expect("the crate should hold a manifest");
        assert!(crate_dir.starts_with(workspace) && crate_dir != workspace);
    }
}
