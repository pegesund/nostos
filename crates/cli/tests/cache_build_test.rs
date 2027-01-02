//! `nostos cache build` writes the cache that is read when the project runs.

use std::path::Path;
use std::process::{Command, Output};

fn nostos(dir: &Path, args: &[&str]) -> Output {
    // Without a copy of the standard library in the real home directory
    Command::new(env!("CARGO_BIN_EXE_nostos")).env("HOME", dir).current_dir(dir).args(args).output().unwrap()
}

#[test]
fn cache_build_writes_the_cache_of_the_project() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cache_build");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("util.nos"), "pub v() = 41\n").unwrap();
    std::fs::write(dir.join("main.nos"), "use util.{v}\n\nmain() = println(\"ran \" ++ show(v() + 1))\n").unwrap();

    let built = nostos(&dir, &["cache", "build"]);
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    assert!(!String::from_utf8_lossy(&built.stdout).contains("ran"), "the program must not run");
    assert!(dir.join(".nostos-cache/util.cache").exists());

    let stale = dir.join(".nostos-cache/removed.cache");
    std::fs::write(&stale, "").unwrap();
    assert!(nostos(&dir, &["cache", "build"]).status.success());
    assert!(!stale.exists(), "the cache of a module that is gone must be removed");

    let run = nostos(&dir, &["."]);
    assert!(String::from_utf8_lossy(&run.stderr).contains("Loaded project from cache"));
    assert!(String::from_utf8_lossy(&run.stdout).contains("ran 42"));

    // Without a default there is nothing to run, but still a project to build
    std::fs::write(dir.join("nostos.toml"), "[project]\nname = \"p\"\n\n[[bin]]\nname = \"a\"\nentry = \"main.main\"\n").unwrap();
    assert!(nostos(&dir, &["cache", "build"]).status.success());

    std::fs::write(dir.join("util.nos"), "pub v() = nosuchname\n").unwrap();
    assert!(!nostos(&dir, &["cache", "build"]).status.success());
}

#[test]
fn cache_build_does_not_need_main_nos() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cache_build_no_main");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    assert!(!nostos(&dir, &["cache", "build"]).status.success(), "this is not a project");

    std::fs::write(dir.join("day01.nos"), "main() = 42\n").unwrap();
    let built = nostos(&dir, &["cache", "build"]);
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    assert!(dir.join(".nostos-cache/day01.cache").exists());
}

#[test]
fn deleting_a_module_invalidates_the_project_cache() {
    // A cached project whose module file is deleted must recompile and report
    // a compile error for the missing module, not load stale bytecode from
    // cache and panic at runtime with "Unknown function".
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cache_deleted_module");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("lib.nos"), "pub apply(x) = x * 5\n").unwrap();
    std::fs::write(dir.join("extra.nos"), "pub boost(x) = x + 100\n").unwrap();
    std::fs::write(
        dir.join("main.nos"),
        "use lib.{apply}\nuse extra.{boost}\n\nmain() = println(boost(apply(10)))\n",
    )
    .unwrap();

    let warm = nostos(&dir, &["."]);
    assert!(String::from_utf8_lossy(&warm.stdout).contains("150"));
    let cached = nostos(&dir, &["."]);
    assert!(String::from_utf8_lossy(&cached.stderr).contains("Loaded project from cache"));

    std::fs::remove_file(dir.join("extra.nos")).unwrap();
    let broken = nostos(&dir, &["."]);
    let stderr = String::from_utf8_lossy(&broken.stderr);
    assert!(
        !stderr.contains("Loaded project from cache"),
        "stale cache was used after a module file was deleted: {stderr}"
    );
    assert!(
        stderr.contains("extra"),
        "expected a compile error naming the missing module: {stderr}"
    );
    assert!(!stderr.contains("Runtime error"), "{stderr}");

    // Restoring the file recovers cleanly.
    std::fs::write(dir.join("extra.nos"), "pub boost(x) = x + 100\n").unwrap();
    let restored = nostos(&dir, &["."]);
    assert!(String::from_utf8_lossy(&restored.stdout).contains("150"));
}
