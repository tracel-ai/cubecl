use cfg_aliases::cfg_aliases;

fn main() {
    // Setup cfg aliases
    cfg_aliases! {
        // Filesystem and environment access for config loading and caching.
        // Keep the OS list in step with the `rusqlite` target table of the
        // manifest.
        std_io: { all(feature = "std", any(target_os = "windows", target_os = "linux", target_os = "macos", target_os = "android")) },
        // Native durable persistence and bundle tooling.
        native_cache: { all(feature = "persistence", std_io) },
        // Browser durable persistence.
        browser_cache: { all(target_family = "wasm", feature = "persistence") },
        // The engine under the database files: SQLite natively, Turso in
        // the browser.
        sqlite_engine: { native_cache },
        turso_engine: { browser_cache },
    }
}
