//! The JSON parser and writer, one case per branch of `json.rs`. Every
//! rejection path has its own case and checks the error and the byte offset it
//! names, because a rejection that points at the wrong byte is a rejection that
//! sends the sender to the wrong place.

use stride_serve::json::{JsonError, Value, parse, write_string};

fn ok(input: &str) -> Value {
    parse(input).unwrap_or_else(|e| panic!("{input:?} was rejected: {e}"))
}

fn err(input: &str) -> JsonError {
    match parse(input) {
        Err(e) => e,
        Ok(v) => panic!("{input:?} was accepted as {v:?}"),
    }
}

fn unexpected(at: usize, found: char) -> JsonError {
    JsonError::Unexpected { at, found }
}

fn number(input: &str) -> f64 {
    match ok(input) {
        Value::Number(n) => n,
        other => panic!("{input:?} parsed as {other:?}"),
    }
}

fn string(input: &str) -> String {
    match ok(input) {
        Value::String(s) => s,
        other => panic!("{input:?} parsed as {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Top level
// ---------------------------------------------------------------------------

#[test]
fn the_three_literals_parse() {
    assert_eq!(ok("null"), Value::Null);
    assert_eq!(ok("true"), Value::Bool(true));
    assert_eq!(ok("false"), Value::Bool(false));
}

#[test]
fn a_literal_that_is_cut_short_or_misspelt_is_unexpected() {
    assert_eq!(err("nul"), unexpected(0, 'n'));
    assert_eq!(err("nulL"), unexpected(0, 'n'));
    assert_eq!(err("tru"), unexpected(0, 't'));
    assert_eq!(err("trux"), unexpected(0, 't'));
    assert_eq!(err("fals"), unexpected(0, 'f'));
    assert_eq!(err("False"), unexpected(0, 'F'));
}

#[test]
fn empty_and_blank_input_is_truncated() {
    assert_eq!(err(""), JsonError::Truncated { at: 0 });
    assert_eq!(err("   "), JsonError::Truncated { at: 3 });
}

#[test]
fn each_json_whitespace_byte_is_skipped_and_no_other_is() {
    for ws in [" ", "\t", "\n", "\r"] {
        assert_eq!(
            ok(&format!("{ws}[{ws}1{ws},{ws}2{ws}]{ws}"))
                .as_array()
                .map(<[_]>::len),
            Some(2)
        );
        assert_eq!(
            ok(&format!("{ws}{{{ws}\"a\"{ws}:{ws}1{ws}}}{ws}")).get("a"),
            Some(&Value::Number(1.0))
        );
    }
    // Vertical tab and form feed are whitespace to some parsers and not to JSON.
    assert_eq!(err("\u{b}1"), unexpected(0, '\u{b}'));
    assert_eq!(err("\u{c}1"), unexpected(0, '\u{c}'));
}

#[test]
fn content_after_the_value_is_trailing() {
    assert_eq!(err("1 2"), JsonError::Trailing { at: 2 });
    assert_eq!(err("{} x"), JsonError::Trailing { at: 3 });
    assert_eq!(err("null,"), JsonError::Trailing { at: 4 });
    assert_eq!(ok("null \n"), Value::Null);
}

#[test]
fn a_byte_that_starts_no_value_is_unexpected() {
    for (input, found) in [
        ("x", 'x'),
        ("}", '}'),
        ("]", ']'),
        (",", ','),
        (":", ':'),
        ("+1", '+'),
        (".5", '.'),
    ] {
        assert_eq!(err(input), unexpected(0, found), "{input:?}");
    }
}

// ---------------------------------------------------------------------------
// Nesting
// ---------------------------------------------------------------------------

fn nested_arrays(levels: usize) -> String {
    format!("{}{}", "[".repeat(levels), "]".repeat(levels))
}

fn nested_objects(levels: usize) -> String {
    format!(
        "{}{{}}{}",
        "{\"a\":".repeat(levels - 1),
        "}".repeat(levels - 1)
    )
}

#[test]
fn nesting_is_allowed_to_the_limit_and_refused_one_past_it() {
    ok(&nested_arrays(65));
    ok(&nested_objects(65));
    assert_eq!(
        err(&nested_arrays(66)),
        JsonError::TooDeep { at: 65, limit: 64 }
    );
    assert_eq!(
        err(&nested_objects(66)),
        JsonError::TooDeep {
            at: 65 * 5,
            limit: 64
        }
    );
}

#[test]
fn a_hostile_depth_is_refused_not_a_stack_overflow() {
    assert!(matches!(
        err(&nested_arrays(100_000)),
        JsonError::TooDeep { .. }
    ));
    assert!(matches!(
        err(&"[".repeat(100_000)),
        JsonError::TooDeep { .. }
    ));
}

// ---------------------------------------------------------------------------
// Arrays
// ---------------------------------------------------------------------------

#[test]
fn arrays_parse_empty_and_with_elements() {
    assert_eq!(ok("[]"), Value::Array(vec![]));
    assert_eq!(ok("[ ]"), Value::Array(vec![]));
    assert_eq!(
        ok("[1,\"a\",[null],{}]"),
        Value::Array(vec![
            Value::Number(1.0),
            Value::String("a".into()),
            Value::Array(vec![Value::Null]),
            Value::Object(Default::default()),
        ])
    );
}

#[test]
fn array_separators_are_checked() {
    assert_eq!(err("[1 2]"), unexpected(3, '2'));
    assert_eq!(err("[1}"), unexpected(2, '}'));
    assert_eq!(err("[1,]"), unexpected(3, ']'));
    assert_eq!(err("[,1]"), unexpected(1, ','));
}

#[test]
fn an_array_that_ends_early_is_truncated() {
    assert_eq!(err("["), JsonError::Truncated { at: 1 });
    assert_eq!(err("[1"), JsonError::Truncated { at: 2 });
    assert_eq!(err("[1,"), JsonError::Truncated { at: 3 });
}

// ---------------------------------------------------------------------------
// Objects
// ---------------------------------------------------------------------------

#[test]
fn objects_parse_empty_and_with_members() {
    assert_eq!(ok("{}"), Value::Object(Default::default()));
    assert_eq!(ok("{ }"), Value::Object(Default::default()));
    let v = ok("{\"a\":1,\"b\":[true]}");
    assert_eq!(v.get("a"), Some(&Value::Number(1.0)));
    assert_eq!(v.get("b"), Some(&Value::Array(vec![Value::Bool(true)])));
}

#[test]
fn a_repeated_key_keeps_the_last_value() {
    assert_eq!(ok("{\"a\":1,\"a\":2}").get("a"), Some(&Value::Number(2.0)));
}

#[test]
fn object_punctuation_is_checked() {
    assert_eq!(err("{\"a\" 1}"), unexpected(5, '1'));
    assert_eq!(err("{\"a\":1 \"b\":2}"), unexpected(7, '"'));
    assert_eq!(err("{\"a\":1]"), unexpected(6, ']'));
    assert_eq!(err("{1:2}"), unexpected(1, '1'));
    assert_eq!(err("{\"a\":1,}"), unexpected(7, '}'));
    assert_eq!(err("{,}"), unexpected(1, ','));
}

#[test]
fn an_object_that_ends_early_is_truncated() {
    assert_eq!(err("{"), JsonError::Truncated { at: 1 });
    assert_eq!(err("{\"a\""), JsonError::Truncated { at: 4 });
    assert_eq!(err("{\"a\":"), JsonError::Truncated { at: 5 });
    assert_eq!(err("{\"a\":1"), JsonError::Truncated { at: 6 });
    assert_eq!(err("{\"a\":1,"), JsonError::Truncated { at: 7 });
}

// ---------------------------------------------------------------------------
// Strings
// ---------------------------------------------------------------------------

#[test]
fn plain_strings_parse() {
    assert_eq!(string("\"\""), "");
    assert_eq!(string("\"abc\""), "abc");
    assert_eq!(string("\"a b\""), "a b");
    assert_eq!(string("\"\u{7f}\""), "\u{7f}");
}

#[test]
fn raw_multibyte_characters_are_copied_whole() {
    assert_eq!(string("\"é\""), "é");
    assert_eq!(string("\"日本\""), "日本");
    assert_eq!(string("\"😀\""), "😀");
}

#[test]
fn every_simple_escape_decodes() {
    for (src, want) in [
        ("\\\"", "\""),
        ("\\\\", "\\"),
        ("\\/", "/"),
        ("\\b", "\u{8}"),
        ("\\f", "\u{c}"),
        ("\\n", "\n"),
        ("\\r", "\r"),
        ("\\t", "\t"),
    ] {
        assert_eq!(string(&format!("\"{src}\"")), want, "{src}");
    }
}

#[test]
fn unicode_escapes_decode_in_either_case_and_at_the_range_edges() {
    assert_eq!(string("\"\\u0041\""), "A");
    assert_eq!(string("\"\\u00e9\""), "é");
    assert_eq!(string("\"\\u00E9\""), "é");
    assert_eq!(string("\"\\u0000\""), "\0");
    assert_eq!(string("\"\\ud7ff\""), "\u{d7ff}");
    assert_eq!(string("\"\\ue000\""), "\u{e000}");
}

#[test]
fn a_surrogate_pair_combines_into_one_character() {
    assert_eq!(string("\"\\ud83d\\ude00\""), "😀");
    assert_eq!(string("\"\\ud800\\udc00\""), "\u{10000}");
    assert_eq!(string("\"\\udbff\\udfff\""), "\u{10ffff}");
}

#[test]
fn an_unterminated_string_is_truncated() {
    assert_eq!(err("\"abc"), JsonError::Truncated { at: 4 });
    assert_eq!(err("\""), JsonError::Truncated { at: 1 });
    assert_eq!(err("\"\\"), JsonError::Truncated { at: 2 });
}

#[test]
fn an_unknown_escape_is_unexpected() {
    assert_eq!(err("\"\\x\""), unexpected(2, 'x'));
    assert_eq!(err("\"\\U0041\""), unexpected(2, 'U'));
    assert_eq!(err("\"\\'\""), unexpected(2, '\''));
}

#[test]
fn a_raw_control_character_is_refused_up_to_and_including_0x1f() {
    for byte in [0x00u8, 0x08, 0x09, 0x0a, 0x0d, 0x1f] {
        let input = format!("\"{}\"", byte as char);
        assert_eq!(err(&input), unexpected(1, byte as char), "{byte:#x}");
    }
    assert_eq!(string("\" \""), " ", "0x20 is the first legal raw byte");
}

#[test]
fn a_malformed_unicode_escape_is_named() {
    // Fewer than four bytes remain.
    assert_eq!(err("\"\\u12\""), JsonError::Truncated { at: 3 });
    assert_eq!(err("\"\\u"), JsonError::Truncated { at: 3 });
    // Four bytes that are not hex digits.
    assert_eq!(err("\"\\uZZZZ\""), JsonError::BadEscape { at: 3 });
    assert_eq!(err("\"\\u00g0\""), JsonError::BadEscape { at: 3 });
    // Four bytes that end inside a multibyte character.
    assert_eq!(err("\"\\u123é\""), JsonError::BadEscape { at: 3 });
}

#[test]
fn an_unpaired_surrogate_is_refused_rather_than_replaced() {
    // High surrogate with nothing after it, with a different escape after it,
    // with plain text after it, and with the wrong kind of escape after it.
    assert_eq!(err("\"\\ud83d\""), JsonError::BadEscape { at: 7 });
    assert_eq!(err("\"\\ud83d\\n\""), JsonError::BadEscape { at: 7 });
    assert_eq!(err("\"\\ud83dx\""), JsonError::BadEscape { at: 7 });
    // High followed by high, by a non-surrogate, and by a value just below the
    // low range.
    assert_eq!(err("\"\\ud83d\\ud83d\""), JsonError::BadEscape { at: 7 });
    assert_eq!(err("\"\\ud83d\\u0041\""), JsonError::BadEscape { at: 7 });
    assert_eq!(err("\"\\ud83d\\udbff\""), JsonError::BadEscape { at: 7 });
    // High followed by the first value past the low range.
    assert_eq!(err("\"\\ud83d\\ue000\""), JsonError::BadEscape { at: 7 });
    // A low surrogate on its own.
    assert_eq!(err("\"\\udc00\""), JsonError::BadEscape { at: 7 });
    assert_eq!(err("\"\\udfff\""), JsonError::BadEscape { at: 7 });
    // It is refused where it stands, not after reading whatever follows.
    assert_eq!(err("\"\\udc00\\u12"), JsonError::BadEscape { at: 7 });
    // The second half must open with a backslash and then a `u`; a bare `u` in
    // its place is not an escape.
    assert_eq!(err("\"\\ud83dude00\""), JsonError::BadEscape { at: 7 });
    // The input may also end right after the first half.
    assert_eq!(err("\"\\ud83d"), JsonError::BadEscape { at: 7 });
    // The low half of a pair is itself cut short.
    assert_eq!(err("\"\\ud83d\\ude"), JsonError::Truncated { at: 9 });
}

// ---------------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------------

#[test]
fn numbers_follow_the_json_grammar() {
    for (src, want) in [
        ("0", 0.0),
        ("-0", 0.0),
        ("7", 7.0),
        ("123", 123.0),
        ("-5", -5.0),
        ("0.5", 0.5),
        ("1.25", 1.25),
        ("1e2", 100.0),
        ("1E2", 100.0),
        ("1e+2", 100.0),
        ("1e-2", 0.01),
        ("1.5e3", 1500.0),
        ("-1.5E-2", -0.015),
        ("0e0", 0.0),
    ] {
        assert_eq!(number(src), want, "{src}");
    }
    assert!(number("123456789012345678901234567890") > 1e29);
}

#[test]
fn a_number_rust_would_take_but_json_does_not_is_refused() {
    for src in [
        "01", "-01", "00", "1.", "1.e5", "-", "-a", "-.5", "1e", "1e+", "1e-", "1ex",
    ] {
        assert_eq!(err(src), JsonError::BadNumber { at: 0 }, "{src}");
    }
    assert_eq!(err("[1.]"), JsonError::BadNumber { at: 1 });
}

#[test]
fn a_number_past_the_range_of_f64_is_refused() {
    assert_eq!(err("1e999"), JsonError::BadNumber { at: 0 });
    assert_eq!(err("-1e999"), JsonError::BadNumber { at: 0 });
}

#[test]
fn a_number_followed_by_junk_is_trailing() {
    assert_eq!(err("1x"), JsonError::Trailing { at: 1 });
    assert_eq!(err("1.5.5"), JsonError::Trailing { at: 3 });
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

#[test]
fn get_finds_a_member_only_on_an_object() {
    let v = ok("{\"a\":1}");
    assert_eq!(v.get("a"), Some(&Value::Number(1.0)));
    assert_eq!(v.get("b"), None);
    assert_eq!(ok("[1]").get("a"), None);
    assert_eq!(ok("1").get("a"), None);
}

#[test]
fn each_accessor_answers_for_its_own_type_only() {
    let one_of_each = [
        Value::Null,
        Value::Bool(true),
        Value::Number(2.5),
        Value::String("x".into()),
        Value::Array(vec![Value::Null]),
        Value::Object(Default::default()),
    ];
    let answering = |f: fn(&Value) -> bool| one_of_each.iter().filter(|v| f(v)).count();

    assert_eq!(answering(|v| v.as_str().is_some()), 1);
    assert_eq!(answering(|v| v.as_f64().is_some()), 1);
    assert_eq!(answering(|v| v.as_bool().is_some()), 1);
    assert_eq!(answering(|v| v.as_array().is_some()), 1);

    assert_eq!(one_of_each[3].as_str(), Some("x"));
    assert_eq!(one_of_each[2].as_f64(), Some(2.5));
    assert_eq!(one_of_each[1].as_bool(), Some(true));
    assert_eq!(Value::Bool(false).as_bool(), Some(false));
    assert_eq!(one_of_each[4].as_array(), Some(&[Value::Null][..]));
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

fn written(s: &str) -> String {
    let mut out = String::new();
    write_string(&mut out, s);
    out
}

#[test]
fn the_writer_escapes_each_special_character() {
    for (raw, want) in [
        ("\"", "\"\\\"\""),
        ("\\", "\"\\\\\""),
        ("\n", "\"\\n\""),
        ("\r", "\"\\r\""),
        ("\t", "\"\\t\""),
        ("\u{8}", "\"\\b\""),
        ("\u{c}", "\"\\f\""),
    ] {
        assert_eq!(written(raw), want, "{raw:?}");
    }
}

#[test]
fn the_writer_uses_four_digit_escapes_for_the_other_control_characters() {
    assert_eq!(written("\0"), "\"\\u0000\"");
    assert_eq!(written("\u{1}"), "\"\\u0001\"");
    assert_eq!(written("\u{1f}"), "\"\\u001f\"");
}

#[test]
fn the_writer_leaves_everything_else_alone() {
    for raw in [" ", "/", "\u{7f}", "é", "😀", "abc"] {
        assert_eq!(written(raw), format!("\"{raw}\""), "{raw:?}");
    }
    assert_eq!(written(""), "\"\"");
}

#[test]
fn the_writer_appends_to_what_is_already_there() {
    let mut out = String::from("x=");
    write_string(&mut out, "a");
    assert_eq!(out, "x=\"a\"");
}

#[test]
fn what_the_writer_writes_the_parser_reads_back() {
    let all: String = (0u32..0x80).filter_map(char::from_u32).collect();
    for text in [all.as_str(), "quote \" slash \\ é 😀 \u{1f}", ""] {
        assert_eq!(string(&written(text)), text);
    }
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

#[test]
fn every_error_names_what_went_wrong_and_where() {
    assert_eq!(
        JsonError::Truncated { at: 3 }.to_string(),
        "input ends mid-value at byte 3"
    );
    assert_eq!(unexpected(4, 'x').to_string(), "unexpected 'x' at byte 4");
    assert_eq!(
        JsonError::BadNumber { at: 5 }.to_string(),
        "malformed number at byte 5"
    );
    assert_eq!(
        JsonError::BadEscape { at: 6 }.to_string(),
        "malformed escape at byte 6"
    );
    assert_eq!(
        JsonError::TooDeep { at: 7, limit: 64 }.to_string(),
        "nesting deeper than 64 at byte 7"
    );
    assert_eq!(
        JsonError::Trailing { at: 8 }.to_string(),
        "trailing content at byte 8"
    );
}
