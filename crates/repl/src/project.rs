//! Which files belong to a project, and which modules they are.

use std::path::{Path, PathBuf};

/// The path of the module in `file`: `utils/math.nos` is `["utils", "math"]`.
/// None when the file is not a `.nos` file under `root`.
pub fn module_path(root: &Path, file: &Path) -> Option<Vec<String>> {
    if file.extension()? != "nos" {
        return None;
    }
    let relative = match file.strip_prefix(root) {
        Ok(relative) => relative.to_path_buf(),
        // The same file can be reached through a symbolic link
        Err(_) => file
            .canonicalize()
            .ok()?
            .strip_prefix(root.canonicalize().ok()?)
            .ok()?
            .to_path_buf(),
    };
    Some(
        relative
            .with_extension("")
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_string())
            .collect(),
    )
}

/// The dotted name of the module in `file`: `utils/math.nos` is `utils.math`.
pub fn module_name(root: &Path, file: &Path) -> Option<String> {
    Some(module_path(root, file)?.join("."))
}

/// All `.nos` files under `root`, sorted, without those in directories that
/// belong to other tools.
pub fn source_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    let (files, errors) = readable_source_files(root);
    match errors.into_iter().next() {
        Some(error) => Err(error),
        None => Ok(files),
    }
}

/// The files that `source_files` gives, without those in directories that
/// cannot be read, and an error for each such directory.
pub fn readable_source_files(root: &Path) -> (Vec<PathBuf>, Vec<String>) {
    let (mut files, mut errors) = (Vec::new(), Vec::new());
    visit(root, &mut files, &mut errors);
    files.sort();
    (files, errors)
}

/// Adds all `.nos` files under `dir` to `files`, in the order of the file system.
pub fn visit_dirs(dir: &Path, files: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut errors = Vec::new();
    visit(dir, files, &mut errors);
    errors.into_iter().next().map_or(Ok(()), Err)
}

/// Whether a directory holds something else than the source files of a project:
/// `.nostos` has packages and caches, `.git` the history, and `node_modules`
/// packages for JavaScript. Tools such as Cargo mark a directory with files
/// that they have built with a `CACHEDIR.TAG`.
fn is_left_out(dir: &Path) -> bool {
    dir.file_name().is_some_and(|name| name == "node_modules" || name.to_string_lossy().starts_with('.'))
        || dir.join("CACHEDIR.TAG").is_file()
}

fn visit(dir: &Path, files: &mut Vec<PathBuf>, errors: &mut Vec<String>) {
    if !dir.is_dir() {
        return;
    }
    let error = |e: std::io::Error| format!("{}: {}", dir.display(), e);
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return errors.push(error(e)),
    };
    for entry in entries {
        let path = match entry {
            Ok(entry) => entry.path(),
            Err(e) => {
                errors.push(error(e));
                continue;
            }
        };
        if path.is_dir() {
            if !is_left_out(&path) {
                visit(&path, files, errors);
            }
        } else if path.extension().is_some_and(|ext| ext == "nos") {
            files.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_module_name_includes_the_directories() {
        let name = |file: &str| module_name(Path::new("/p"), Path::new(file));
        assert_eq!(name("/p/main.nos").as_deref(), Some("main"));
        assert_eq!(name("/p/utils/math.nos").as_deref(), Some("utils.math"));
        assert_eq!(name("/p/notes.txt"), None);
        assert_eq!(name("/elsewhere/math.nos"), None);
    }

    #[test]
    fn test_source_files_are_found_in_subdirectories() {
        let dir = tempfile::tempdir().unwrap();
        for file in ["math.nos", "utils/math.nos", ".nostos/dep.nos", "utils/readme.md"] {
            let path = dir.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        let expected = vec![dir.path().join("math.nos"), dir.path().join("utils/math.nos")];
        assert_eq!(source_files(dir.path()).unwrap(), expected);
    }

    #[test]
    fn test_directories_of_other_tools_are_left_out() {
        let dir = tempfile::tempdir().unwrap();
        for file in [
            ".git/a.nos", ".idea/a.nos", "node_modules/b/b.nos", "ext/target/debug/c.nos", "ext/target/CACHEDIR.TAG",
            "target/d.nos", "ext/e.nos",
        ] {
            let path = dir.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        // Any other `target` is a directory like all others
        let expected = vec![dir.path().join("ext/e.nos"), dir.path().join("target/d.nos")];
        assert_eq!(source_files(dir.path()).unwrap(), expected);
    }

    #[cfg(unix)]
    #[test]
    fn test_directory_that_cannot_be_read() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let secret = dir.path().join("secret");
        std::fs::write(dir.path().join("a.nos"), "").unwrap();
        std::fs::create_dir(&secret).unwrap();
        std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(0o000)).unwrap();
        let is_unreadable = std::fs::read_dir(&secret).is_err();
        let (files, errors) = readable_source_files(dir.path());
        let all = source_files(dir.path());
        std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(files, vec![dir.path().join("a.nos")]);
        // The superuser can read it
        if is_unreadable {
            assert!(errors.len() == 1 && errors[0].contains("secret"), "{:?}", errors);
            assert!(all.is_err());
        }
    }
}
