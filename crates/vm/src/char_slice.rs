//! Parts of a string by character position, without copying the rest of it.

/// The byte offset of character `n`, or the length of `s` when it has no more
/// than `n` characters.
fn char_offset(s: &str, n: usize) -> usize {
    match s.as_bytes().get(..n) {
        // Fewer than n bytes, so fewer than n characters too.
        None => s.len(),
        Some(head) if head.is_ascii() => n,
        Some(_) => s.char_indices().nth(n).map_or(s.len(), |(offset, _)| offset),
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
