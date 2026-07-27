//! A JSON parser and writer for exactly the shapes this server exchanges.
//!
//! Written here because the project takes no third-party runtime dependencies.
//! Deliberately not a general JSON library: it parses into an owned tree, has
//! no serde integration, and makes no attempt at streaming or at zero-copy.
//! What it does do is refuse anything it does not understand by name, rather
//! than accepting it loosely, because a request that is silently
//! reinterpreted is worse than one that is rejected.

use std::collections::BTreeMap;
use std::fmt;

/// Why a document was rejected.
#[derive(Debug, PartialEq)]
pub enum JsonError {
    /// Ran out of input mid-value.
    Truncated { at: usize },
    /// A byte that cannot start or continue the value being read.
    Unexpected { at: usize, found: char },
    /// A number that is not finite or does not parse.
    BadNumber { at: usize },
    /// A `\u` escape that is not four hex digits or is an unpaired surrogate.
    BadEscape { at: usize },
    /// Nesting past the configured limit, which is how a small hostile input
    /// turns into a stack overflow.
    TooDeep { at: usize, limit: usize },
    /// Content after the top-level value.
    Trailing { at: usize },
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { at } => write!(f, "input ends mid-value at byte {at}"),
            Self::Unexpected { at, found } => {
                write!(f, "unexpected {found:?} at byte {at}")
            }
            Self::BadNumber { at } => write!(f, "malformed number at byte {at}"),
            Self::BadEscape { at } => write!(f, "malformed escape at byte {at}"),
            Self::TooDeep { at, limit } => {
                write!(f, "nesting deeper than {limit} at byte {at}")
            }
            Self::Trailing { at } => write!(f, "trailing content at byte {at}"),
        }
    }
}

/// Nesting limit. A few hundred is far past anything this schema uses, and
/// stops a deeply nested hostile body from exhausting the stack.
const MAX_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(m) => m.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(v) => Some(v),
            _ => None,
        }
    }
}

pub fn parse(input: &str) -> Result<Value, JsonError> {
    let bytes = input.as_bytes();
    let mut p = Parser { bytes, at: 0 };
    p.skip_ws();
    let v = p.value(0)?;
    p.skip_ws();
    if p.at != bytes.len() {
        return Err(JsonError::Trailing { at: p.at });
    }
    Ok(v)
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn expect(&mut self, b: u8) -> Result<(), JsonError> {
        match self.peek() {
            Some(c) if c == b => {
                self.at += 1;
                Ok(())
            }
            Some(c) => Err(JsonError::Unexpected {
                at: self.at,
                found: c as char,
            }),
            None => Err(JsonError::Truncated { at: self.at }),
        }
    }

    fn literal(&mut self, word: &str, value: Value) -> Result<Value, JsonError> {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(value)
        } else {
            Err(JsonError::Unexpected {
                at: self.at,
                found: self.peek().unwrap_or(b'?') as char,
            })
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth > MAX_DEPTH {
            return Err(JsonError::TooDeep {
                at: self.at,
                limit: MAX_DEPTH,
            });
        }
        match self.peek() {
            None => Err(JsonError::Truncated { at: self.at }),
            Some(b'n') => self.literal("null", Value::Null),
            Some(b't') => self.literal("true", Value::Bool(true)),
            Some(b'f') => self.literal("false", Value::Bool(false)),
            Some(b'"') => self.string().map(Value::String),
            Some(b'[') => self.array(depth),
            Some(b'{') => self.object(depth),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            Some(c) => Err(JsonError::Unexpected {
                at: self.at,
                found: c as char,
            }),
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.at += 1;
            return Ok(Value::Array(out));
        }
        loop {
            self.skip_ws();
            out.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(Value::Array(out));
                }
                Some(c) => {
                    return Err(JsonError::Unexpected {
                        at: self.at,
                        found: c as char,
                    });
                }
                None => return Err(JsonError::Truncated { at: self.at }),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.expect(b'{')?;
        let mut out = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(Value::Object(out));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            self.expect(b':')?;
            self.skip_ws();
            let value = self.value(depth + 1)?;
            out.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(Value::Object(out));
                }
                Some(c) => {
                    return Err(JsonError::Unexpected {
                        at: self.at,
                        found: c as char,
                    });
                }
                None => return Err(JsonError::Truncated { at: self.at }),
            }
        }
    }

    fn hex4(&mut self) -> Result<u16, JsonError> {
        let end = self.at + 4;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or(JsonError::Truncated { at: self.at })?;
        let text = std::str::from_utf8(slice).map_err(|_| JsonError::BadEscape { at: self.at })?;
        let v = u16::from_str_radix(text, 16).map_err(|_| JsonError::BadEscape { at: self.at })?;
        self.at = end;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let c = self.peek().ok_or(JsonError::Truncated { at: self.at })?;
            match c {
                b'"' => {
                    self.at += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.at += 1;
                    let e = self.peek().ok_or(JsonError::Truncated { at: self.at })?;
                    self.at += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            // Surrogate pairs must be paired. An unpaired one
                            // cannot become a char and is rejected rather than
                            // replaced, so a mangled body is not silently
                            // turned into a plausible prompt.
                            let ch = if (0xD800..0xDC00).contains(&hi) {
                                let at = self.at;
                                self.expect(b'\\').map_err(|_| JsonError::BadEscape { at })?;
                                self.expect(b'u').map_err(|_| JsonError::BadEscape { at })?;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(JsonError::BadEscape { at });
                                }
                                let combined = 0x1_0000
                                    + (((hi as u32) - 0xD800) << 10)
                                    + ((lo as u32) - 0xDC00);
                                char::from_u32(combined)
                                    .ok_or(JsonError::BadEscape { at })?
                            } else {
                                char::from_u32(hi as u32)
                                    .ok_or(JsonError::BadEscape { at: self.at })?
                            };
                            out.push(ch);
                        }
                        other => {
                            return Err(JsonError::Unexpected {
                                at: self.at - 1,
                                found: other as char,
                            });
                        }
                    }
                }
                // Control characters are not legal raw inside a JSON string.
                0x00..=0x1F => {
                    return Err(JsonError::Unexpected {
                        at: self.at,
                        found: c as char,
                    });
                }
                _ => {
                    // Copy one whole UTF-8 character.
                    let rest = &self.bytes[self.at..];
                    let text = std::str::from_utf8(rest)
                        .map_err(|_| JsonError::Unexpected { at: self.at, found: '?' })?;
                    let ch = text.chars().next().ok_or(JsonError::Truncated { at: self.at })?;
                    out.push(ch);
                    self.at += ch.len_utf8();
                }
            }
        }
    }

    fn number(&mut self) -> Result<Value, JsonError> {
        // The JSON grammar, not "whatever f64::from_str accepts". Rust's
        // parser takes `01`, `1.`, `1e` and `+1`, none of which are JSON, and
        // accepting them means the server reads a body the sender did not
        // write.
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        // int = "0" | [1-9] digit*
        match self.peek() {
            Some(b'0') => {
                self.at += 1;
                if matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    return Err(JsonError::BadNumber { at: start });
                }
            }
            Some(c) if c.is_ascii_digit() => {
                while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    self.at += 1;
                }
            }
            _ => return Err(JsonError::BadNumber { at: start }),
        }
        // frac = "." digit+
        if self.peek() == Some(b'.') {
            self.at += 1;
            if !matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                return Err(JsonError::BadNumber { at: start });
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.at += 1;
            }
        }
        // exp = ("e" | "E") ["+" | "-"] digit+
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            if !matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                return Err(JsonError::BadNumber { at: start });
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.at += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.at])
            .map_err(|_| JsonError::BadNumber { at: start })?;
        let n: f64 = text.parse().map_err(|_| JsonError::BadNumber { at: start })?;
        if !n.is_finite() {
            return Err(JsonError::BadNumber { at: start });
        }
        Ok(Value::Number(n))
    }
}

/// Appends `s` as a quoted JSON string.
///
/// Escaping is the part of writing JSON that fails silently: an unescaped
/// quote or newline in generated text produces a body that parses into
/// something different from what was generated, or fails to parse at a point
/// far from the cause.
pub fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str("\\u");
                for shift in [12, 8, 4, 0] {
                    let nibble = ((c as u32) >> shift) & 0xF;
                    out.push(char::from_digit(nibble, 16).unwrap_or('0'));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
