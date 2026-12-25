//! Conversion between LSP positions and byte offsets.
//!
//! LSP counts columns in UTF-16 code units, while Rust strings are indexed by
//! bytes. The two agree only for ASCII text.

use std::ops::Range as ByteRange;

use tower_lsp_server::ls_types::{Position, Range};

/// The byte offset in `line` of a column in UTF-16 code units. A column past
/// the end gives the end, and one inside a character gives its start.
pub fn byte_column(line: &str, utf16_column: usize) -> usize {
    let mut units = 0;
    for (byte, ch) in line.char_indices() {
        units += ch.len_utf16();
        if units > utf16_column {
            return byte;
        }
    }
    line.len()
}

/// The column in UTF-16 code units of a byte offset in `line`.
pub fn utf16_column(line: &str, byte: usize) -> u32 {
    line[..byte].encode_utf16().count() as u32
}

/// The byte offset in `text` of an LSP position, or None when the text has no
/// such line.
pub fn byte_offset(text: &str, position: Position) -> Option<usize> {
    let mut start = 0;
    for _ in 0..position.line {
        start += text[start..].find('\n')? + 1;
    }
    let line = text[start..].split('\n').next().unwrap_or("");
    let line = line.strip_suffix('\r').unwrap_or(line);
    Some(start + byte_column(line, position.character as usize))
}

/// The LSP position of a byte offset in `text`.
pub fn position(text: &str, offset: usize) -> Position {
    let before = &text[..offset];
    let line_start = before.rfind('\n').map_or(0, |newline| newline + 1);
    Position {
        line: before.matches('\n').count() as u32,
        character: utf16_column(&text[line_start..], offset - line_start),
    }
}

pub fn range(text: &str, span: &ByteRange<usize>) -> Range {
    Range { start: position(text, span.start), end: position(text, span.end) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_column_counts_utf16_units() {
        // å is 2 bytes and 1 unit, 😀 is 4 bytes and 2 units
        let line = "å😀x";
        assert_eq!(byte_column(line, 0), 0);
        assert_eq!(byte_column(line, 1), 2);
        assert_eq!(byte_column(line, 2), 2, "inside the surrogate pair");
        assert_eq!(byte_column(line, 3), 6);
        assert_eq!(byte_column(line, 4), 7);
        assert_eq!(byte_column(line, 99), 7);
    }

    #[test]
    fn test_utf16_column_is_the_inverse_of_byte_column() {
        let line = "å😀x";
        for (byte, column) in [(0, 0), (2, 1), (6, 3), (7, 4)] {
            assert_eq!(utf16_column(line, byte), column);
            assert_eq!(byte_column(line, column as usize), byte);
        }
    }

    #[test]
    fn test_byte_offset_finds_the_line() {
        let text = "å\r\nab\n";
        assert_eq!(byte_offset(text, Position::new(0, 9)), Some(2));
        assert_eq!(byte_offset(text, Position::new(1, 1)), Some(5));
        assert_eq!(byte_offset(text, Position::new(2, 0)), Some(7));
        assert_eq!(byte_offset(text, Position::new(3, 0)), None);
    }

    #[test]
    fn test_position_is_the_inverse_of_byte_offset() {
        let text = "a\r\nå😀x\n";
        for offset in [0, 1, 3, 5, 9, 10] {
            assert_eq!(byte_offset(text, position(text, offset)), Some(offset));
        }
        let start = Position { line: 1, character: 1 };
        let end = Position { line: 1, character: 3 };
        assert_eq!(range(text, &(5..9)), Range { start, end });
    }
}
