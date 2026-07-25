//! Byte-level alphabet mapping and Unicode L/N classification.
//!
//! The byte-level map is GPT-2's `bytes_to_unicode`: the vocabulary and merges
//! are expressed in it, so raw bytes are mapped into it before lookup and back
//! out on decode. Letter/Number classification uses the generated ranges in
//! [`crate::unicode_tables`], which the pre-tokenizer needs and Rust std does
//! not provide.

use std::cmp::Ordering;

use crate::unicode_tables::{LETTER_RANGES, NUMBER_RANGES};

/// Whether a byte maps to itself under GPT-2's byte-level alphabet (the
/// printable-ASCII and high-Latin bytes).
const fn is_printable_byte(b: u32) -> bool {
    (0x21 <= b && b <= 0x7E) || (0xA1 <= b && b <= 0xAC) || (0xAE <= b && b <= 0xFF)
}

/// GPT-2 `bytes_to_unicode`: byte -> code point. Printable bytes map to
/// themselves; the rest map to `0x100 + n` in byte order.
const fn byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut b = 0usize;
    let mut n = 0u32;
    while b < 256 {
        let cp = if is_printable_byte(b as u32) {
            b as u32
        } else {
            let c = 0x100 + n;
            n += 1;
            c
        };
        table[b] = match char::from_u32(cp) {
            Some(c) => c,
            None => '\0',
        };
        b += 1;
    }
    table
}

/// The forward map, byte -> mapped char.
pub const BYTE_TO_CHAR: [char; 256] = byte_to_char();

/// Highest code point the map uses, so the reverse table can be a flat array.
const REVERSE_LEN: usize = 0x144;

/// The reverse map, mapped code point -> byte, or -1 for an unused code point.
pub const fn char_to_byte() -> [i16; REVERSE_LEN] {
    let mut table = [-1i16; REVERSE_LEN];
    let mut b = 0usize;
    while b < 256 {
        table[BYTE_TO_CHAR[b] as usize] = b as i16;
        b += 1;
    }
    table
}

pub const CHAR_TO_BYTE: [i16; REVERSE_LEN] = char_to_byte();

/// Recovers the byte a mapped char stands for, or `None` if the char is not in
/// the byte-level alphabet.
pub fn byte_of(c: char) -> Option<u8> {
    let cp = c as usize;
    if cp < REVERSE_LEN && CHAR_TO_BYTE[cp] >= 0 {
        Some(CHAR_TO_BYTE[cp] as u8)
    } else {
        None
    }
}

fn in_ranges(ranges: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                Ordering::Greater
            } else if cp > hi {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

/// Unicode General_Category = L (Letter), matching the regex `\p{L}`.
pub fn is_letter(c: char) -> bool {
    in_ranges(LETTER_RANGES, c)
}

/// Unicode General_Category = N (Number), matching the regex `\p{N}`.
pub fn is_number(c: char) -> bool {
    in_ranges(NUMBER_RANGES, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_map_round_trips_every_byte() {
        for b in 0u16..256 {
            let c = BYTE_TO_CHAR[b as usize];
            assert_eq!(byte_of(c), Some(b as u8), "byte {b:#04x} -> {c:?}");
        }
        // Space and newline take the GPT-2 substitute glyphs.
        assert_eq!(BYTE_TO_CHAR[0x20], 'Ġ');
        assert_eq!(BYTE_TO_CHAR[0x0A], 'Ċ');
        // Printable bytes map to themselves.
        assert_eq!(BYTE_TO_CHAR[b'a' as usize], 'a');
        assert_eq!(byte_of('a'), Some(b'a'));
    }

    #[test]
    fn char_map_is_a_bijection() {
        let mut seen = std::collections::HashSet::new();
        for (b, c) in BYTE_TO_CHAR.iter().enumerate() {
            assert!(seen.insert(*c), "duplicate glyph at byte {b}");
        }
    }

    #[test]
    fn letter_and_number_match_general_category_not_is_alphabetic() {
        // Ordinary letters and digits.
        assert!(is_letter('A') && is_letter('z') && is_letter('好') && is_letter('Я'));
        assert!(is_number('5') && is_number('\u{0665}')); // arabic-indic five
        assert!(!is_letter('5') && !is_number('A'));

        // Boundary cases where std `char::is_alphabetic` diverges from \p{L}:
        // Nl (letter number) is a Number, not a Letter.
        let roman_eight = '\u{2167}'; // Ⅷ
        assert!(roman_eight.is_alphabetic(), "precondition: std calls it alphabetic");
        assert!(!is_letter(roman_eight), "\\p{{L}} must exclude Nl");
        assert!(is_number(roman_eight), "\\p{{N}} must include Nl");

        // Other_Alphabetic combining mark (Mn) is neither Letter nor Number.
        let ypogegrammeni = '\u{0345}';
        assert!(ypogegrammeni.is_alphabetic(), "precondition: std calls it alphabetic");
        assert!(!is_letter(ypogegrammeni) && !is_number(ypogegrammeni));

        // No (other number), e.g. superscript two, is a Number, not a Letter.
        assert!(is_number('\u{00B2}') && !is_letter('\u{00B2}'));
    }

    #[test]
    fn table_records_its_unicode_version() {
        assert_eq!(crate::unicode_tables::UNICODE_VERSION, "15.0.0");
    }
}
