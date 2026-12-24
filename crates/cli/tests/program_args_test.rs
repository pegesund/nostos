//! `Env.args()` is the interpreter, the script and the arguments of the
//! program. Everything after `--` is for the program.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// A directory with a script and a project that print their arguments. It is
/// also the home directory, so that the real one is not touched.
fn directory() -> &'static Path {
    static DIRECTORY: OnceLock<PathBuf> = OnceLock::new();
    DIRECTORY.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("program_args");
        let source = "main() = println(\"args \" ++ Env.args().drop(1).join(\" \"))\n";
        std::fs::create_dir_all(dir.join("project")).unwrap();
        std::fs::write(dir.join("script.nos"), source).unwrap();
        std::fs::write(dir.join("project/main.nos"), source).unwrap();
        std::fs::write(
            dir.join("project/nostos.toml"),
            "[project]\nname = \"p\"\n\n[[bin]]\nname = \"one\"\nentry = \"main.main\"\n",
        ).unwrap();
        // Compiling the standard library takes most of the time of a run
        Command::new(env!("CARGO_BIN_EXE_nostos")).env("HOME", &dir).arg("--build-cache").output().unwrap();
        dir
    })
}

/// Runs `nostos` with the arguments and returns what the program got after the
/// interpreter. `SCRIPT` and `PROJECT` stand for the paths of the two.
fn program_args(args: &[&str]) -> String {
    let dir = directory();
    let script = dir.join("script.nos").to_str().unwrap().to_string();
    let project = dir.join("project").to_str().unwrap().to_string();
    let out = Command::new(env!("CARGO_BIN_EXE_nostos"))
        .env("HOME", dir)
        .args(args.iter().map(|arg| match *arg {
            "SCRIPT" => script.as_str(),
            "PROJECT" => project.as_str(),
            arg => arg,
        }))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout.lines().find_map(|line| line.strip_prefix("args ")).unwrap_or_else(|| {
        panic!("{:?} did not run the program: {}{}", args, stdout, String::from_utf8_lossy(&out.stderr))
    });
    line.replace(&script, "SCRIPT").replace(&project, "PROJECT")
}

#[test]
fn everything_after_two_dashes_is_for_the_program() {
    assert_eq!(program_args(&["SCRIPT", "--", "--bin", "x", "-h", "--"]), "SCRIPT --bin x -h --");
    assert_eq!(program_args(&["SCRIPT", "a", "--", "--version"]), "SCRIPT a --version");
    assert_eq!(program_args(&["--no-jit", "--", "SCRIPT", "--check"]), "SCRIPT --check");
    assert_eq!(program_args(&["PROJECT", "--bin", "one", "--", "--bin", "two"]), "PROJECT --bin two");
}

#[test]
fn options_of_nostos_are_not_arguments_of_the_program() {
    assert_eq!(program_args(&["--no-jit", "SCRIPT", "a"]), "SCRIPT a");
    assert_eq!(program_args(&["SCRIPT", "a", "--no-jit", "b"]), "SCRIPT a b");
    assert_eq!(program_args(&["PROJECT", "--bin", "one", "a"]), "PROJECT a");
}

#[test]
fn unknown_options_after_the_script_are_for_the_program() {
    assert_eq!(program_args(&["SCRIPT", "--lines", "a", "-w"]), "SCRIPT --lines a -w");
}
