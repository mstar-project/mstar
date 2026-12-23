//! Stop strings, matched on the decoded answer as it streams.

/// The longest stop string a request takes, in characters
/// (`adapters.MAX_STOP_CHARS`): each feed scans the held text for every stop.
pub const MAX_STOP_CHARS: usize = 256;

/// `stops`, sent as the request field `field` (chat's `stop`, Messages'
/// `stop_sequences`), capped as OpenAI caps `stop`: at most 4, none empty, each
/// of at most [`MAX_STOP_CHARS`] characters, as every token is matched against
/// each (`adapters.check_stop_strings`).
pub fn check_stops(stops: &[String], field: &str) -> Result<(), String> {
    if stops.len() > 4 {
        return Err(format!("{field} takes at most 4 strings, got {}", stops.len()));
    }
    if stops.iter().any(String::is_empty) {
        return Err("a stop string cannot be empty".to_string());
    }
    if stops.iter().any(|s| s.chars().count() > MAX_STOP_CHARS) {
        return Err(format!(
            "a stop string takes at most {MAX_STOP_CHARS} characters"
        ));
    }
    Ok(())
}

/// The stop strings a chat's reply ends at, and whether the stop that ends it
/// goes out as the end of the answer (`include_stop_str_in_output`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stops {
    pub strings: Vec<String>,
    pub include: bool,
}

impl Stops {
    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }
}

/// Ends a text at the first of its stops to appear. `feed` holds back the end
/// that may be the start of a stop (at most the longest stop less one
/// character) and returns the text that may go out, with the stop once one has
/// appeared; the text after the stop never goes out, nor the stop itself unless
/// `include`. The request caps the stops' number and length, as each feed
/// scans every one.
pub struct StopMatcher {
    stops: Vec<String>,
    include: bool,
    held: String,
    /// The space a parser holds after `held` ([`space`](Self::space)), which
    /// no stop ends in. It comes again at the start of the next `feed`, or as
    /// all of a `drop`.
    pending: String,
}

impl StopMatcher {
    pub fn new(stops: Stops) -> Self {
        Self {
            stops: stops.strings,
            include: stops.include,
            held: String::new(),
            pending: String::new(),
        }
    }

    /// The stop that completes first in `text`: its end and length. Of two
    /// that end together, the longer started first.
    fn first_stop(&self, text: &str) -> Option<(usize, usize, String)> {
        self.stops
            .iter()
            .filter_map(|s| {
                text.find(s.as_str())
                    .map(|i| (i + s.len(), std::cmp::Reverse(s.len()), s))
            })
            .min()
            .map(|(end, std::cmp::Reverse(len), stop)| (end, len, stop.clone()))
    }

    pub fn feed(&mut self, fed: &str) -> (String, Option<String>) {
        // `fed` starts with the pending space, if there is one
        debug_assert!(
            fed.starts_with(&self.pending),
            "fed {fed:?} did not start with pending {:?}",
            self.pending
        );
        self.pending.clear();
        let mut text = std::mem::take(&mut self.held);
        text.push_str(fed);
        if let Some((end, len, stop)) = self.first_stop(&text) {
            text.truncate(if self.include { end } else { end - len });
            return (text, Some(stop));
        }
        let keep = self
            .stops
            .iter()
            .map(|s| started(&text, s))
            .max()
            .unwrap_or(0);
        self.held = text.split_off(text.len() - keep);
        (text, None)
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// `text` ends the answer and drops, unless a stop ends in it: what goes
    /// out (the held text, or the text up to the stop, through it if
    /// `include`) and the stop if one has appeared. Nothing stays held.
    pub fn drop(&mut self, text: &str) -> (String, Option<String>) {
        debug_assert!(
            self.pending.is_empty() || text == self.pending,
            "dropped {text:?} did not match pending {:?}",
            self.pending
        );
        let held = self.held.clone();
        let (out, stop) = self.feed(text);
        if stop.is_some() {
            return (out, stop);
        }
        self.held.clear();
        (held, None)
    }

    /// `space` follows the text so far, but the parser holds it: it comes
    /// again at the start of the next `feed`, or as a `drop`. A stop that ends
    /// in it ends the text now, with the result it would get then: the text
    /// up to the stop (through it if `include`) and the stop. Otherwise nothing
    /// goes out.
    pub fn space(&mut self, space: &str) -> (String, Option<String>) {
        let seen = self.held.len() + self.pending.len();
        self.pending.push_str(space);
        // no stop ends in what was seen before, so a new one ends in `space`
        // and starts at most the longest stop less one byte before it: only
        // that window is searched, however long the run of space
        let longest = self.stops.iter().map(String::len).max().unwrap_or(0);
        let mut from = seen.saturating_sub(longest.saturating_sub(1));
        let window = if from < self.held.len() {
            while !self.held.is_char_boundary(from) {
                from -= 1;
            }
            format!("{}{}", &self.held[from..], self.pending)
        } else {
            let mut at = from - self.held.len();
            while !self.pending.is_char_boundary(at) {
                at -= 1;
            }
            from = self.held.len() + at;
            self.pending[at..].to_string()
        };
        let Some((end, len, stop)) = self.first_stop(&window) else {
            return (String::new(), None);
        };
        let mut text = std::mem::take(&mut self.held);
        text.push_str(&std::mem::take(&mut self.pending));
        text.truncate(from + if self.include { end } else { end - len });
        (text, Some(stop))
    }
}

/// Length of the longest end of `text` that begins `stop`, short of all of it.
fn started(text: &str, stop: &str) -> usize {
    let Some(&first) = stop.as_bytes().first() else {
        return 0;
    };
    let from = text.len().saturating_sub(stop.len() - 1);
    // such an end starts at a byte equal to the stop's first, which no UTF-8
    // continuation byte is, so it starts a character
    text.as_bytes()[from..]
        .iter()
        .enumerate()
        .filter(|&(_, &b)| b == first)
        .map(|(i, _)| &text[from + i..])
        .find(|end| stop.starts_with(end))
        .map_or(0, str::len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher(stops: &[&str], include: bool) -> StopMatcher {
        StopMatcher::new(Stops {
            strings: stops.iter().map(|s| s.to_string()).collect(),
            include,
        })
    }

    fn stopped(stops: &[&str], text: &str, size: usize) -> (String, Option<String>) {
        stopped_by(matcher(stops, false), text, size)
    }

    fn stopped_by(mut m: StopMatcher, text: &str, size: usize) -> (String, Option<String>) {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::new();
        for piece in chars.chunks(size) {
            let (emitted, stop) = m.feed(&piece.iter().collect::<String>());
            out.push_str(&emitted);
            if stop.is_some() {
                return (out, stop);
            }
        }
        out.push_str(&m.flush());
        (out, None)
    }

    #[test]
    fn a_stop_string_ends_the_text_in_any_chunking() {
        for (stops, text, want, stop) in [
            (&["END"][..], "abcENDdef", "abc", Some("END")),
            (&["END"], "abcENdef", "abcENdef", None),
            (&["xyz", "y"], "axyz", "ax", Some("y")), // the stop that completes first wins
            (&["ab", "abc"], "xabcd", "x", Some("ab")),
            (&["abc", "ab"], "xabcd", "x", Some("ab")),
            (&["bc", "abc"], "zabcd", "z", Some("abc")), // of two ending together, the longer
            (&["\n\n"], "a\nb\n\nc", "a\nb", Some("\n\n")),
            (&["é😀"], "aé😀b", "a", Some("é😀")),
        ] {
            for size in [1, 2, 3, text.chars().count()] {
                let got = stopped(stops, text, size);
                assert_eq!(
                    got,
                    (want.to_string(), stop.map(str::to_string)),
                    "{text:?} in {size}s"
                );
            }
        }
    }

    #[test]
    fn an_included_stop_string_ends_the_text_with_it_in_any_chunking() {
        for (stops, text, want, stop) in [
            (&["END"][..], "abcENDdef", "abcEND", Some("END")),
            (&["END"], "abcENdef", "abcENdef", None),
            (&["xyz", "y"], "axyz", "axy", Some("y")),
            (&["ab", "abc"], "xabcd", "xab", Some("ab")),
            (&["abc", "ab"], "xabcd", "xab", Some("ab")),
            (&["bc", "abc"], "zabcd", "zabc", Some("abc")),
            (&["\n\n"], "a\nb\n\nc", "a\nb\n\n", Some("\n\n")),
            (&["é😀"], "aé😀b", "aé😀", Some("é😀")),
        ] {
            for size in [1, 2, 3, text.chars().count()] {
                let got = stopped_by(matcher(stops, true), text, size);
                assert_eq!(
                    got,
                    (want.to_string(), stop.map(str::to_string)),
                    "{text:?} in {size}s"
                );
            }
        }
    }

    fn check_split_stop(stops: &[&str], text: &str, before: &str, stop: &str) {
        for size in [1, 2] {
            for (include, end) in [(false, ""), (true, stop)] {
                assert_eq!(
                    stopped_by(matcher(stops, include), text, size),
                    (format!("{before}{end}"), Some(stop.to_string())),
                    "{text:?} in {size}s, include={include}"
                );
            }
        }
    }

    #[test]
    fn repeated_prefixes_release_only_the_characters_before_the_match() {
        check_split_stop(&["aab"], "aaab", "a", "aab");
        check_split_stop(&["abab"], "ababab", "", "abab");
        check_split_stop(&["abab"], "abaabab", "aba", "abab");
    }

    #[test]
    fn an_unfinished_repeated_prefix_flushes_once() {
        for (stop, text, emitted, held) in [
            ("aab", "aaa", "a", "aa"),
            ("abab", "abaaba", "aba", "aba"),
        ] {
            for include in [false, true] {
                for size in [1, 2] {
                    let mut m = matcher(&[stop], include);
                    let mut out = String::new();
                    for piece in text.chars().collect::<Vec<_>>().chunks(size) {
                        let (part, hit) = m.feed(&piece.iter().collect::<String>());
                        assert_eq!(hit, None);
                        out.push_str(&part);
                    }
                    assert_eq!(out, emitted);
                    assert_eq!(m.flush(), held);
                    assert_eq!(m.flush(), "");
                }
            }
        }
    }

    #[test]
    fn multibyte_stops_slice_cleanly_after_partial_matches() {
        let stops = ["é😀", "日本語"];
        check_split_stop(&stops, "a界éx🙂é😀後z", "a界éx🙂", stops[0]);
        check_split_stop(&stops, "a界日本x🙂日本語後z", "a界日本x🙂", stops[1]);
    }

    #[test]
    fn a_stop_string_holds_back_only_what_may_start_it() {
        for (include, end) in [(false, ""), (true, "</answer>")] {
            let mut m = matcher(&["</answer>"], include);
            assert_eq!(m.feed("plain text"), ("plain text".to_string(), None));
            assert_eq!(m.feed(" and </ans"), (" and ".to_string(), None));
            assert_eq!(m.feed("wer"), (String::new(), None));
            assert_eq!(m.feed(">!"), (end.to_string(), Some("</answer>".to_string())));
        }
    }

    #[test]
    fn a_stop_in_dropped_space_goes_out_only_when_included() {
        // the space a parser drops at the end of the answer: a stop that ends in
        // it goes out through its end, and the rest of the space does not
        for (include, want) in [(false, ""), (true, "\n\n")] {
            let mut m = matcher(&["\n\n"], include);
            assert_eq!(m.feed("Done.\n"), ("Done.".to_string(), None));
            assert_eq!(m.drop("\n \n"), (want.to_string(), Some("\n\n".to_string())));
        }
        // a space no stop ends in still drops
        let mut m = matcher(&["\n\n"], true);
        assert_eq!(m.feed("Done. "), ("Done. ".to_string(), None));
        assert_eq!(m.drop("\n"), (String::new(), None));
    }

    #[test]
    fn a_stop_in_held_space_ends_the_text_when_the_space_arrives() {
        let hit = |s: &str| Some(s.to_string());
        for (include, want) in [(false, ""), (true, "\n\n")] {
            let mut m = matcher(&["\n\n"], include);
            assert_eq!(m.feed("Done."), ("Done.".to_string(), None));
            assert_eq!(m.space("\n"), (String::new(), None));
            assert_eq!(m.space("\n"), (want.to_string(), hit("\n\n")));
        }
        // a stop that starts in the held text and ends in the space
        for (include, want) in [(false, ""), (true, ".\n")] {
            let mut m = matcher(&[".\n"], include);
            assert_eq!(m.feed("Done."), ("Done".to_string(), None));
            assert_eq!(m.space("\n"), (want.to_string(), hit(".\n")));
        }
        // a long run of space: the search starts inside a character, so it
        // moves back to that character's start
        for (include, want) in [(false, "\u{3000}"), (true, "\u{3000}\u{3000}\n")] {
            let mut m = matcher(&["\u{3000}\n", "abcde"], include);
            assert_eq!(m.feed("x"), ("x".to_string(), None));
            assert_eq!(m.space("\u{3000}\u{3000}"), (String::new(), None));
            assert_eq!(m.space("\n"), (want.to_string(), hit("\u{3000}\n")));
        }
    }

    #[test]
    fn held_space_no_stop_ends_in_comes_again_once() {
        for include in [false, true] {
            // in the next text, which goes out with it once
            let mut m = matcher(&["\n\n"], include);
            assert_eq!(m.feed("Done."), ("Done.".to_string(), None));
            assert_eq!(m.space(" \n"), (String::new(), None));
            assert_eq!(m.feed(" \nmore"), (" \nmore".to_string(), None));
            // or as space that drops
            let mut m = matcher(&["\n\n"], include);
            assert_eq!(m.feed("Done."), ("Done.".to_string(), None));
            assert_eq!(m.space(" \n"), (String::new(), None));
            assert_eq!(m.drop(" \n"), (String::new(), None));
            assert_eq!(m.flush(), "");
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "did not start with pending")]
    fn feed_checks_pending_prefix_in_debug() {
        let mut m = matcher(&["\n\n"], false);
        assert_eq!(m.space(" "), (String::new(), None));
        let _ = m.feed("more");
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "did not match pending")]
    fn drop_checks_pending_text_in_debug() {
        let mut m = matcher(&["\n\n"], false);
        assert_eq!(m.space(" "), (String::new(), None));
        let _ = m.drop("  ");
    }
}
