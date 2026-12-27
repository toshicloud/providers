//! [`Timestamp`], a point in time as whole seconds and nanoseconds, written in JSON as RFC 3339 text.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

const SECONDS_PER_DAY: i64 = 86_400;
/// `0001-01-01T00:00:00Z`, the earliest instant the JSON form writes.
const MIN_SECONDS: i64 = -62_135_596_800;
/// `9999-12-31T23:59:59Z`, the latest instant the JSON form writes.
const MAX_SECONDS: i64 = 253_402_300_799;

/// A point in time, counted from the Unix epoch.
///
/// ```
/// use toshi_model_wires::types::Timestamp;
///
/// let at = Timestamp { seconds: 784_111_777, nanos: 500_000_000 };
/// assert_eq!(serde_json::to_value(at).unwrap(), "1994-11-06T08:49:37.500Z");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Timestamp {
    /// Whole seconds since the Unix epoch, negative before it.
    pub seconds: i64,
    /// Nanoseconds after `seconds`, from 0 to 999,999,999, before the epoch too.
    pub nanos: i32,
}

/// The days from the Unix epoch to a Gregorian date, by counting years from March so a leap day ends its year.
fn days_from_date(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year.rem_euclid(400);
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    era * 146_097 + year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year - 719_468
}

/// The Gregorian date `days` after the Unix epoch, the inverse of [`days_from_date`].
fn date_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted = (5 * day_of_year + 2) / 153;
    let month = if shifted < 10 {
        shifted + 3
    } else {
        shifted - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day_of_year - (153 * shifted + 2) / 5 + 1)
}

fn format(at: Timestamp) -> Option<String> {
    let nanos = u32::try_from(at.nanos)
        .ok()
        .filter(|&nanos| nanos < 1_000_000_000)?;
    if !(MIN_SECONDS..=MAX_SECONDS).contains(&at.seconds) {
        return None;
    }
    let (year, month, day) = date_from_days(at.seconds.div_euclid(SECONDS_PER_DAY));
    let time = at.seconds.rem_euclid(SECONDS_PER_DAY);
    let (hour, minute, second) = (time / 3600, time / 60 % 60, time % 60);
    let fraction = match nanos {
        0 => String::new(),
        nanos if nanos % 1_000_000 == 0 => format!(".{:03}", nanos / 1_000_000),
        nanos if nanos % 1000 == 0 => format!(".{:06}", nanos / 1000),
        nanos => format!(".{nanos:09}"),
    };
    Some(format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}{fraction}Z"
    ))
}

/// The number `text` writes in ASCII digits alone, within `range`.
fn digits(text: &str, width: usize, range: std::ops::RangeInclusive<i64>) -> Option<i64> {
    (text.len() == width && text.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| text.parse().ok())?
        .filter(|number| range.contains(number))
}

fn parse(text: &str) -> Option<Timestamp> {
    let (date, rest) = text.split_once(['T', 't'])?;
    let mut date = date.split('-');
    let year = digits(date.next()?, 4, 1..=9999)?;
    let month = digits(date.next()?, 2, 1..=12)?;
    let day = digits(date.next()?, 2, 1..=31)?;
    let days = days_from_date(year, month, day);
    // A day past its month's end counts on into the next month, so it doesn't come back as itself.
    if date.next().is_some() || date_from_days(days) != (year, month, day) {
        return None;
    }
    let zone = rest.find(['Z', 'z', '+', '-'])?;
    let (time, zone) = rest.split_at(zone);
    let offset = match zone.split_at_checked(1)? {
        ("Z" | "z", "") => 0,
        (sign @ ("+" | "-"), zone) => {
            let (hours, minutes) = zone.split_once(':')?;
            let offset = digits(hours, 2, 0..=23)? * 3600 + digits(minutes, 2, 0..=59)? * 60;
            if sign == "-" { -offset } else { offset }
        }
        _ => return None,
    };
    let (time, fraction) = time
        .split_once('.')
        .map_or((time, None), |(time, fraction)| (time, Some(fraction)));
    let nanos = match fraction {
        None => 0,
        Some(fraction) if (1..=9).contains(&fraction.len()) => {
            digits(&format!("{fraction:0<9}"), 9, 0..=999_999_999)?
        }
        Some(_) => return None,
    };
    let mut time = time.split(':');
    let hour = digits(time.next()?, 2, 0..=23)?;
    let minute = digits(time.next()?, 2, 0..=59)?;
    let second = digits(time.next()?, 2, 0..=59)?;
    if time.next().is_some() {
        return None;
    }
    let seconds = days * SECONDS_PER_DAY + hour * 3600 + minute * 60 + second - offset;
    let nanos = i32::try_from(nanos).ok()?;
    (MIN_SECONDS..=MAX_SECONDS)
        .contains(&seconds)
        .then_some(Timestamp { seconds, nanos })
}

impl Serialize for Timestamp {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let text = format(*self).ok_or_else(|| {
            ser::Error::custom("a timestamp is outside the years 1 to 9999, or its nanos aren't a fraction of a second")
        })?;
        serializer.serialize_str(&text)
    }
}

impl<'de> Deserialize<'de> for Timestamp {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        parse(&text)
            .ok_or_else(|| de::Error::custom(format!("{text:?} isn't an RFC 3339 timestamp")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_timestamp_reads_back_what_it_writes() {
        for (seconds, nanos, text) in [
            (0, 0, "1970-01-01T00:00:00Z"),
            (-1, 999_999_999, "1969-12-31T23:59:59.999999999Z"),
            (784_111_777, 0, "1994-11-06T08:49:37Z"),
            (951_782_400, 120_000_000, "2000-02-29T00:00:00.120Z"),
            (4_107_542_400, 1000, "2100-03-01T00:00:00.000001Z"),
            (MIN_SECONDS, 0, "0001-01-01T00:00:00Z"),
            (MAX_SECONDS, 0, "9999-12-31T23:59:59Z"),
        ] {
            let at = Timestamp { seconds, nanos };
            assert_eq!(format(at).as_deref(), Some(text));
            assert_eq!(parse(text), Some(at), "{text}");
        }
    }

    #[test]
    fn an_offset_is_taken_off_and_a_bad_text_is_refused() {
        assert_eq!(
            parse("1970-01-01T01:30:00+01:30"),
            Some(Timestamp::default())
        );
        assert_eq!(
            parse("1969-12-31T23:00:00-01:00"),
            Some(Timestamp::default())
        );
        for bad in [
            "",
            "1970-01-01",
            "1970-01-01T00:00:00",
            "1970-02-29T00:00:00Z",
            "2100-02-29T00:00:00Z",
            "1970-13-01T00:00:00Z",
            "1970-01-01T24:00:00Z",
            "1970-01-01T00:00:60Z",
            "1970-01-01T00:00:00.Z",
            "1970-01-01T00:00:00.1234567890Z",
            "1970-01-01T00:00:00+1:00",
            "1970-01-01T00:00:00Zx",
            "+970-01-01T00:00:00Z",
            "0001-01-01T00:00:00+00:01",
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn an_instant_the_json_form_cannot_write_is_an_error() {
        for (seconds, nanos) in [
            (MAX_SECONDS + 1, 0),
            (MIN_SECONDS - 1, 0),
            (0, -1),
            (0, 1_000_000_000),
        ] {
            assert!(serde_json::to_value(Timestamp { seconds, nanos }).is_err());
        }
    }
}
