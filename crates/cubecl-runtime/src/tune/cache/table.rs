#[cfg(persistence)]
use alloc::string::String;
#[cfg(persistence)]
use alloc::vec::Vec;
#[cfg(persistence)]
use cubecl_environment::persistence::{Namespace, NamespaceRoot};
#[cfg(persistence)]
use serde::{Deserialize, Serialize};

#[cfg(persistence)]
use crate::config::compilation::OptimizationLevel;
#[cfg(persistence)]
use crate::namespace_version::NamespaceVersion;
#[cfg(persistence)]
use crate::tune::AutotuneResult;

/// The layout version of the tables: how they are named and what their rows hold, bumped when
/// either changes.
///
/// Version 2 stores `winner_index` and `threshold_fraction` where version 1 stored
/// `fastest_index` and `threshold`: a table of version 1 is dropped rather than misread.
/// Version 3 stores each candidate's `std_dev` where version 2 stored a `variance`.
#[cfg(persistence)]
pub static TABLE_LAYOUT_VERSION: NamespaceVersion =
    NamespaceVersion::new(NamespaceRoot::AUTOTUNE, LAYOUT_PREFIX, 3);

/// The table entry a tune is stored under.
#[cfg(persistence)]
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, Clone, Hash)]
pub struct TuneEntry<K> {
    /// The autotune key identifying the operation.
    pub key: K,
    /// The checksum of the candidate list the key was tuned under: a tune under another list
    /// tunes another problem.
    pub checksum: String,
}

/// The tune a table stores for one entry.
///
/// Only [`winner_index`](Self::winner_index) is read back: a look-up seeds the in-memory cache
/// from it and nothing else. Everything below it is stored so a cache entry can be inspected after
/// the fact — why a kernel won, against which measurements, and under which bounds — which is the
/// question that cannot be answered from a live process once tuning is over. That is also why the
/// type is `pub`: reading an entry back is the point.
#[cfg(persistence)]
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, Clone)]
pub struct StoredTune {
    /// The index of the candidate the key runs: the winner of its race, under the race's rules,
    /// where a round robin or a short circuit may make a candidate other than the best-scored one
    /// win. Read under its earlier name too, which tables written before hold.
    #[serde(alias = "decided_index")]
    pub winner_index: usize,
    /// Every candidate's result, measured ones first, fastest first (Arrival Usage).
    pub results: Vec<AutotuneResult>,
    /// The bounds the tune was measured against, where the set has a bounds generator.
    pub bounds: Option<crate::tune::Bounds>,
    /// The time limit the bounds set, if any.
    pub limit: Option<core::time::Duration>,
}

/// The table a [`TuneTracker`](crate::tune::cache::tracker::TuneTracker) stores its tunes in,
/// whether or not it persists them.
#[cfg(persistence)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneTable {
    /// The namespace the table is stored under: what a [record](crate::tune::TuneRecord) names it by.
    pub namespace: String,
    /// The environment generation the in-memory tunes were built under, or last reset to; see
    /// [`cubecl_environment::environment::generation`].
    pub generation: u32,
}

/// What the segment numbering a table layout starts with, as in `layout-v1`.
pub const LAYOUT_PREFIX: &str = "layout-v";

/// What names the table one tuner stores its tunes in on one hardware.
///
/// # Assumptions
///
/// - Neither name holds a `/`: the namespace joins them with one.
#[cfg(persistence)]
#[derive(Clone, Copy, Debug)]
pub struct TuneTableName<'a> {
    /// The hardware the tunes were measured on, as its
    /// [`HardwareIdentity`](crate::device::HardwareIdentity) displays.
    pub hardware: &'a str,
    /// The tuner, named by the code that declared it.
    pub tuner: &'a str,
    /// Whether the answers were measured with
    /// [register spills refused](crate::config::compilation::CompilationConfig::refuse_register_spills),
    /// which drops the candidates that spill from the race. Refusing spills
    /// [to a race's warmups alone](crate::config::compilation::CompilationConfig::refuse_register_spills_in_races)
    /// does not key it.
    pub refuses_register_spills: bool,
    /// The configured LLVM optimization level. A level other than the default gets a table of its
    /// own whatever the runtime, so tunes measured at lower optimization never serve default `O3`
    /// runs.
    pub opt_level: OptimizationLevel,
}

#[cfg(persistence)]
impl TuneTableName<'_> {
    /// The namespace the table is stored under.
    ///
    /// # Guarantees
    ///
    /// - It reads `autotune/<version>/layout-v<layout>/<hardware>/<tuner>`, the layout a reader
    ///   of the environment parses.
    /// - With spills refused, the tuner segment carries `@no-spills`: an answer a spilling
    ///   candidate won is never served to a process that refuses it.
    /// - With a non-default optimization level, the tuner segment ends in `@O0`, `@O1`, or `@O2`:
    ///   a tune measured at lower optimization is never served to a default `O3` run.
    pub fn namespace(&self) -> Namespace {
        let Self {
            hardware,
            tuner,
            refuses_register_spills,
            opt_level,
        } = self;
        let policy = if *refuses_register_spills {
            NO_SPILLS_SUFFIX
        } else {
            ""
        };
        let tuner = opt_level.tag_namespace(&alloc::format!("{tuner}{policy}"), TAG_SEPARATOR);
        TABLE_LAYOUT_VERSION.namespace(&alloc::format!("{hardware}/{tuner}"))
    }
}

/// What a table's tuner segment ends with when its answers were measured with spills refused.
#[cfg(persistence)]
const NO_SPILLS_SUFFIX: &str = "@no-spills";

/// What separates a table's tuner from the optimization level its answers were measured at.
#[cfg(persistence)]
const TAG_SEPARATOR: char = '@';

#[cfg(all(test, persistence))]
mod tests {
    use super::*;

    #[test]
    fn refused_spills_name_a_table_of_their_own() {
        let name = |refuses_register_spills| {
            TuneTableName {
                hardware: "gfx1151",
                tuner: "matmul",
                refuses_register_spills,
                opt_level: OptimizationLevel::O3,
            }
            .namespace()
        };

        assert_ne!(name(true).as_str(), name(false).as_str());
        assert_eq!(
            name(false).as_str(),
            TABLE_LAYOUT_VERSION.namespace("gfx1151/matmul").as_str(),
            "the table of answers with spills accepted keeps its name"
        );
    }

    #[test]
    fn non_default_opt_levels_name_a_table_of_their_own() {
        let name = |opt_level| {
            TuneTableName {
                hardware: "gfx1151",
                tuner: "matmul",
                refuses_register_spills: false,
                opt_level,
            }
            .namespace()
        };

        assert_eq!(
            name(OptimizationLevel::O3).as_str(),
            TABLE_LAYOUT_VERSION.namespace("gfx1151/matmul").as_str(),
            "default O3 keeps the existing table name"
        );
        assert_ne!(
            name(OptimizationLevel::O3).as_str(),
            name(OptimizationLevel::O1).as_str()
        );
        assert_ne!(
            name(OptimizationLevel::O0).as_str(),
            name(OptimizationLevel::O1).as_str()
        );
        assert_ne!(
            name(OptimizationLevel::O1).as_str(),
            name(OptimizationLevel::O2).as_str()
        );
    }

    /// A row a table stored when the winner's index was named `decided_index` still reads.
    #[test]
    fn a_row_stored_under_the_earlier_name_reads() {
        let row = serde_json::json!({
            "decided_index": 2,
            "results": [],
            "bounds": null,
            "limit": null,
        });

        let read: StoredTune = serde_json::from_value(row).unwrap();

        assert_eq!(read.winner_index, 2);
    }
}
