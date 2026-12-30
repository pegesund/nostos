//! Parts of a string by character position, without copying the rest of it.

/// The byte offset of character `n`, or the length of `s` when it has no more
/// than `n` characters.
fn char_offset(s: &str, n: usize) -> usize {
    match s.as_bytes().get(..n) {
        // Fewer than n bytes, so fewer than n characters too.
        None => s.len(),
        Some(head) if head.is_ascii() => n,
        Some(_) => {
            // `Chars::nth` skips whole blocks, `CharIndices` does not.
            let mut rest = s.chars();
            rest.nth(n - 1); // An empty head is ASCII, so n is not 0.
            s.len() - rest.as_str().len()
        }
    }
}

pub fn take_chars(s: &str, n: usize) -> &str {
    &s[..char_offset(s, n)]
}

pub fn drop_chars(s: &str, n: usize) -> &str {
    &s[char_offset(s, n)..]
}

/// The characters from `start` up to `end`. Bounds after the end of the string
/// are moved to its end, and the result is empty when `end` is before `start`.
pub fn char_slice(s: &str, start: usize, end: usize) -> &str {
    take_chars(drop_chars(s, start), end.saturating_sub(start))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition that the functions must agree with.
    fn slice_by_collecting(s: &str, start: usize, end: usize) -> String {
        s.chars().take(end).skip(start).collect()
    }

    #[test]
    fn slices_agree_with_collected_characters() {
        let bounds = [0, 1, 2, 3, 4, 5, 6, 8, 11, 12, 100, usize::MAX];
        for s in ["", "a", "hello world", "å", "blå 😀 bær", "abcdé", "e\u{301}x"] {
            for start in bounds {
                assert_eq!(take_chars(s, start), slice_by_collecting(s, 0, start));
                assert_eq!(drop_chars(s, start), slice_by_collecting(s, start, usize::MAX));
                for end in bounds {
                    assert_eq!(
                        char_slice(s, start, end),
                        slice_by_collecting(s, start, end),
                        "{s:?} from {start} to {end}"
                    );
                }
            }
        }
    }
}
