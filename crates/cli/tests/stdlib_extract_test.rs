//! The standard library in the home directory is the one built into `nostos`.

use std::path::Path;
use std::process::Command;

#[test]
fn an_old_copy_with_the_same_version_number_is_replaced() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("stdlib_extract");
    let _ = std::fs::remove_dir_all(&dir);
    let stdlib = dir.join(".nostos/stdlib");
    std::fs::create_dir_all(&stdlib).unwrap();
    std::fs::write(stdlib.join(".version"), env!("CARGO_PKG_VERSION")).unwrap();
    std::fs::write(stdlib.join("json.nos"), "pub broken() = 1 + \"a\"\n").unwrap();
    std::fs::write(dir.join("main.nos"), "main() = println(\"ran\")\n").unwrap();
    // Away from the repository, whose own stdlib is found first
    let exe = dir.join("nostos");
    std::fs::copy(env!("CARGO_BIN_EXE_nostos"), &exe).unwrap();
    let run = || Command::new(&exe).env("HOME", &dir).current_dir(&dir).arg("main.nos").output().unwrap();

    let first = run();
    assert!(String::from_utf8_lossy(&first.stdout).contains("ran"), "{}", String::from_utf8_lossy(&first.stderr));
    assert!(!std::fs::read_to_string(stdlib.join("json.nos")).unwrap().contains("broken"));

    let second = String::from_utf8_lossy(&run().stderr).to_string();
    assert!(!second.contains("Extracting"), "an up to date copy must be kept: {second}");
}
