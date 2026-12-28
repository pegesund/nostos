//! `nostos <directory> --entry module.function` runs any function in a
//! project, with the whole project loaded.

use std::path::Path;
use std::process::{Command, Output};

fn project(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        let path = dir.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    dir
}

fn nostos(path: &Path, args: &[&str]) -> Output {
    // Without a copy of the standard library in the real home directory
    static HOME: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    let home = HOME.get_or_init(|| tempfile::tempdir().unwrap());
    Command::new(env!("CARGO_BIN_EXE_nostos"))
        .env("HOME", home.path())
        .arg(path)
        .args(args)
        .output()
        .unwrap()
}

/// The last line of stdout, which is the value the entry point returned.
fn value(out: &Output) -> String {
    assert!(out.status.success(), "failed: {}", stderr(out));
    String::from_utf8_lossy(&out.stdout).lines().last().unwrap_or("").to_string()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).to_string()
}

const UTIL: (&str, &str) = ("util.nos", "pub v() = 41\n");
const DAY01: (&str, &str) = ("day01.nos", "use util.{v}\n\nmain() = v() + 1\n");

#[test]
fn runs_a_module_that_imports_its_neighbour_without_main_nos() {
    let dir = project(&[UTIL, DAY01]);
    assert_eq!(value(&nostos(dir.path(), &["--entry", "day01.main"])), "42");
}

#[test]
fn runs_a_function_in_a_module_in_a_subdirectory() {
    let dir = project(&[UTIL, ("tools/gen.nos", "use util.{v}\n\nrun() = v() + 2\n")]);
    assert_eq!(value(&nostos(dir.path(), &["--entry", "tools.gen.run"])), "43");
}

#[test]
fn overrides_main_nos_and_the_default_bin() {
    let dir = project(&[
        UTIL,
        DAY01,
        ("main.nos", "main() = 1\n"),
        ("nostos.toml", "[project]\nname = \"p\"\n\n[[bin]]\nname = \"m\"\nentry = \"main.main\"\ndefault = true\n"),
    ]);
    assert_eq!(value(&nostos(dir.path(), &[])), "1");
    assert_eq!(value(&nostos(dir.path(), &["--entry", "day01.main"])), "42");
}

#[test]
fn checks_a_project_that_needs_an_entry_point() {
    let toml = ("nostos.toml", "[project]\nname = \"p\"\n");
    for files in [vec![UTIL, DAY01], vec![UTIL, DAY01, toml]] {
        let dir = project(&files);
        let check = nostos(dir.path(), &["--check"]);
        assert!(check.status.success(), "{}", stderr(&check));
        assert!(!nostos(dir.path(), &[]).status.success(), "there is nothing to run");

        std::fs::write(dir.path().join("util.nos"), "pub v() = nosuchname\n").unwrap();
        let check = nostos(dir.path(), &["--check"]);
        assert!(!check.status.success());
        assert!(stderr(&check).contains("nosuchname"), "{}", stderr(&check));
    }
}

#[test]
fn reports_an_entry_point_that_does_not_exist() {
    let dir = project(&[UTIL, DAY01]);
    let out = nostos(dir.path(), &["--entry", "day01.nope"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("Entry point 'day01.nope' not found"), "{}", stderr(&out));
}

#[test]
fn reports_an_entry_point_that_takes_parameters() {
    let dir = project(&[("day01.nos", "run(n: Int) = n + 1\n")]);
    let out = nostos(dir.path(), &["--entry", "day01.run"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("Entry point 'day01.run' must not take parameters"), "{}", stderr(&out));
}

#[test]
fn needs_a_directory_a_value_and_no_bin() {
    let dir = project(&[UTIL, DAY01]);
    let out = nostos(&dir.path().join("util.nos"), &["--entry", "util.v"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("--entry requires a project directory"), "{}", stderr(&out));

    let out = nostos(dir.path(), &["--entry"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("--entry requires an entry point"), "{}", stderr(&out));

    let out = nostos(dir.path(), &["--entry", "day01.main", "--bin", "x"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("--entry and --bin cannot be combined"), "{}", stderr(&out));
}

/// The error for a single file with an import from its directory must not
/// send the user to a command that fails for lack of a main.nos.
#[test]
fn single_file_error_suggests_the_entry_point() {
    let dir = project(&[UTIL, DAY01]);
    let out = nostos(&dir.path().join("day01.nos"), &[]);
    assert!(!out.status.success());
    let text = stderr(&out) + &String::from_utf8_lossy(&out.stdout);
    let expected = format!("nostos {} --entry day01.main", dir.path().display());
    assert!(text.contains(&expected), "{}", text);
}

/// With [[bin]] entries, the directory alone can run another program.
#[test]
fn single_file_error_suggests_the_entry_point_for_main_nos_in_a_project_with_bins() {
    let main = ("main.nos", "use util.{v}\n\nmain() = v() + 1\n");
    let server = ("server.nos", "main() = 7\n");
    let toml = ("nostos.toml", "[project]\nname = \"p\"\n\n[[bin]]\nname = \"s\"\nentry = \"server.main\"\ndefault = true\n");
    let error = |dir: &tempfile::TempDir| {
        let out = nostos(&dir.path().join("main.nos"), &[]);
        assert!(!out.status.success());
        stderr(&out) + &String::from_utf8_lossy(&out.stdout)
    };
    let dir = project(&[UTIL, main, server, toml]);
    let text = error(&dir);
    assert!(text.contains(&format!("nostos {} --entry main.main", dir.path().display())), "{}", text);
    assert_eq!(value(&nostos(dir.path(), &["--entry", "main.main"])), "42");

    let text = error(&project(&[UTIL, main]));
    assert!(!text.contains("--entry"), "{}", text);
}
