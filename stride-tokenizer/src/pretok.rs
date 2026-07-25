//! Pre-tokenization: the Llama 3 split, ported from llama.cpp's hand-written
//! `unicode_regex_split_custom_llama3` so the ordered-alternation and lookahead
//! behaviour matches the oracle exactly rather than approximately.
//!
//! The pattern it realizes, from Meta's `llama3/tokenizer.py`:
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|`
//! ` ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

use crate::unicode::{is_letter, is_number};

/// Splits `text` into pre-token pieces, as byte-slice borrows in order.
pub fn split(text: &str) -> Vec<&str> {
    let cpts: Vec<char> = text.chars().collect();
    let n = cpts.len();
    if n == 0 {
        return Vec::new();
    }

    let mut boff = Vec::with_capacity(n + 1);
    let mut b = 0;
    for &c in &cpts {
        boff.push(b);
        b += c.len_utf8();
    }
    boff.push(text.len());

    let letter = |p: usize| p < n && is_letter(cpts[p]);
    let number = |p: usize| p < n && is_number(cpts[p]);
    let ws = |p: usize| p < n && cpts[p].is_whitespace();
    // A char that is none of whitespace, letter, number: the `[^\s\p{L}\p{N}]`
    // class. Out of range is not in the class.
    let punct = |p: usize| {
        p < n && {
            let c = cpts[p];
            !(c.is_whitespace() || is_letter(c) || is_number(c))
        }
    };

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        let start = pos;
        let ch = cpts[pos];

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == '\'' && pos + 1 < n {
            let n1 = cpts[pos + 1].to_ascii_lowercase();
            if matches!(n1, 's' | 't' | 'm' | 'd') {
                ranges.push((start, pos + 2));
                pos += 2;
                continue;
            }
            if pos + 2 < n {
                let n2 = cpts[pos + 2].to_ascii_lowercase();
                if (n2 == 'e' && (n1 == 'r' || n1 == 'v')) || (n1 == 'l' && n2 == 'l') {
                    ranges.push((start, pos + 3));
                    pos += 3;
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(ch == '\r' || ch == '\n' || number(pos)) && (letter(pos) || letter(pos + 1)) {
            pos += 1;
            while letter(pos) {
                pos += 1;
            }
            ranges.push((start, pos));
            continue;
        }

        // \p{N}{1,3}
        if number(pos) {
            let mut ini = pos;
            while number(pos) {
                pos += 1;
                if pos - ini >= 3 {
                    ranges.push((ini, pos));
                    ini = pos;
                }
            }
            if pos > ini {
                ranges.push((ini, pos));
            }
            continue;
        }

        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
        let after_space = ch == ' ';
        let cp2 = pos + after_space as usize;
        // `(?!ws|letter|number)` on the char after an optional leading space;
        // an out-of-range position satisfies it, matching llama.cpp's flags{}.
        let punct_lead = if cp2 < n { punct(cp2) } else { true };
        if punct_lead {
            pos += after_space as usize;
            while punct(pos) {
                pos += 1;
            }
            while pos < n && matches!(cpts[pos], '\r' | '\n') {
                pos += 1;
            }
            ranges.push((start, pos));
            continue;
        }

        // \s*[\r\n]+  |  \s+(?!\S)  |  \s+
        let mut nw = 0;
        let mut last_nl_end = 0;
        while ws(pos + nw) {
            if matches!(cpts[pos + nw], '\r' | '\n') {
                last_nl_end = pos + nw + 1;
            }
            nw += 1;
        }
        if last_nl_end > 0 {
            ranges.push((start, last_nl_end));
            pos = last_nl_end;
        } else if nw > 1 && pos + nw < n {
            ranges.push((start, pos + nw - 1));
            pos += nw - 1;
        } else if nw > 0 {
            ranges.push((start, pos + nw));
            pos += nw;
        } else {
            pos += 1;
            ranges.push((start, pos));
        }
    }

    ranges.iter().map(|&(a, c)| &text[boff[a]..boff[c]]).collect()
}

#[cfg(test)]
mod tests {
    use super::split;

    #[test]
    fn splits_match_the_llama3_pattern() {
        assert_eq!(split("hello world"), vec!["hello", " world"]);
        assert_eq!(split(" hello"), vec![" hello"]);
        assert_eq!(split("  hello"), vec![" ", " hello"]);
        // \p{N}{1,3}: digits group in threes.
        assert_eq!(split("1234567"), vec!["123", "456", "7"]);
        // Contractions split off, case-insensitively.
        assert_eq!(split("don't"), vec!["don", "'t"]);
        assert_eq!(split("I'VE"), vec!["I", "'VE"]);
        // Interior and trailing whitespace: last space attaches to the word,
        // a lone trailing space stands alone.
        assert_eq!(split("a  b "), vec!["a", " ", " b", " "]);
        // A newline run is its own piece.
        assert_eq!(split("a\n\nb"), vec!["a", "\n\n", "b"]);
        assert_eq!(split(""), Vec::<&str>::new());
    }

    #[test]
    fn a_lone_space_before_a_non_letter_stands_alone() {
        // The `\s+(?!\S)` alternation only fires for runs longer than one, so a
        // single space here falls through to plain `\s+` and is its own piece.
        // A space before a letter is taken by the letter alternation instead,
        // which is why this case needs a digit to reach the whitespace rules.
        assert_eq!(split("a 5"), vec!["a", " ", "5"]);
        assert_eq!(split(" 5"), vec![" ", "5"]);
        assert_eq!(split("year 2024 was"), vec!["year", " ", "202", "4", " was"]);
    }

    #[test]
    fn every_contraction_suffix_splits_on_its_own() {
        // Each suffix followed by more letters, which is where the contraction
        // alternation is observable: without it the letter alternation would
        // swallow the whole run as one piece.
        for (text, want) in [
            ("'say", vec!["'s", "ay"]),
            ("'tay", vec!["'t", "ay"]),
            ("'may", vec!["'m", "ay"]),
            ("'day", vec!["'d", "ay"]),
            ("'reay", vec!["'re", "ay"]),
            ("'veay", vec!["'ve", "ay"]),
            ("'llay", vec!["'ll", "ay"]),
        ] {
            assert_eq!(split(text), want, "contraction split for {text:?}");
        }
    }
}
