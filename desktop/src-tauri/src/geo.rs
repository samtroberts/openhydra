//! Which country an IP address is in, for the Network view's Region columns and map.
//!
//! The lookup is local: a table bundled with the app (`data/ip-country.bin`, built by
//! `ops/geo/build_ip_country.py` from DB-IP's free "IP to Country Lite" list, CC BY 4.0) is searched
//! on this computer, for addresses this computer already sees (the peers it is connected to
//! directly, the servers it uses, its own external address). Nothing is sent anywhere, and a peer
//! reached only through a relay has no address to look up. The list is a month's snapshot and is
//! right to the country most of the time, not always: the app says "about".
//!
//! Wherever a result is shown the app credits DB-IP with a link, as its licence asks.
//!
//! City level: the same publisher's "IP to City Lite" list (CC BY 4.0 too) names the city, region
//! and rough coordinates of an address. It is about 125 MB, so it isn't bundled: the user fetches
//! it from the Network screen and it is kept in `~/.openhydra/geo/`. While it is there, lookups use
//! it (read with the `maxminddb` crate, memory-mapped); otherwise they fall back to the bundled
//! country table. Either way the lookup happens on this computer.

use std::net::IpAddr;
use std::sync::OnceLock;

static TABLE: &[u8] = include_bytes!("../data/ip-country.bin");

/// Where the parts of [`TABLE`] are (see the build script for the layout).
struct Layout {
    month: String,
    codes: &'static [u8],
    v4_starts: &'static [u8],
    v4_codes: &'static [u8],
    v6_starts: &'static [u8],
    v6_codes: &'static [u8],
}

fn layout() -> Option<&'static Layout> {
    static LAYOUT: OnceLock<Option<Layout>> = OnceLock::new();
    LAYOUT.get_or_init(|| parse(TABLE)).as_ref()
}

fn parse(t: &'static [u8]) -> Option<Layout> {
    if t.get(..8)? != b"OHIPCC1\n" {
        return None;
    }
    let month = String::from_utf8_lossy(t.get(8..15)?).into_owned();
    let mut at: usize = 16;
    let mut take = |n: usize| -> Option<&'static [u8]> {
        let s = t.get(at..at.checked_add(n)?)?;
        at += n;
        Some(s)
    };
    let count = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
    let n_codes = count(take(4)?);
    let codes = take(n_codes.checked_mul(2)?)?;
    let n4 = count(take(4)?);
    let v4_starts = take(n4.checked_mul(4)?)?;
    let v4_codes = take(n4)?;
    let n6 = count(take(4)?);
    let v6_starts = take(n6.checked_mul(8)?)?;
    let v6_codes = take(n6)?;
    Some(Layout { month, codes, v4_starts, v4_codes, v6_starts, v6_codes })
}

/// The index of the last range starting at or before `key`, among `n` ranges read by `start_at`.
fn range_of(n: usize, key: u64, start_at: impl Fn(usize) -> u64) -> Option<usize> {
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if start_at(mid) <= key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo.checked_sub(1)
}

/// The City Lite file, once opened.
pub struct CityDb {
    reader: maxminddb::Reader<maxminddb::Mmap>,
    /// The month the list was built ("2026-12").
    pub month: String,
}

/// What the City Lite list says of an address.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CityPlace {
    pub country: String,
    pub continent: Option<String>,
    pub city: Option<String>,
    pub region: Option<String>,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
}

#[derive(serde::Deserialize, Default)]
struct Names {
    en: Option<String>,
}
#[derive(serde::Deserialize, Default)]
struct Named {
    #[serde(default)]
    names: Names,
}
#[derive(serde::Deserialize, Default)]
struct Coded {
    code: Option<String>,
    iso_code: Option<String>,
}
#[derive(serde::Deserialize, Default)]
struct Location {
    latitude: Option<f64>,
    longitude: Option<f64>,
}
#[derive(serde::Deserialize, Default)]
struct CityRecord {
    #[serde(default)]
    city: Named,
    #[serde(default)]
    continent: Coded,
    #[serde(default)]
    country: Coded,
    #[serde(default)]
    location: Location,
    #[serde(default)]
    subdivisions: Vec<Named>,
}

/// "2026-12" for a build time in unix seconds (the list is named by its month).
pub fn month_of(build_epoch: u64) -> String {
    // Days since 1970-01-01 to a civil year and month (Howard Hinnant's algorithm).
    let z = (build_epoch / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}")
}

impl CityDb {
    /// Open the City Lite file at `path`. It must be that list (its own metadata says so) and
    /// answer a lookup, or it is refused: a wrong or cut-short file is never used.
    pub fn open(path: &std::path::Path) -> Result<CityDb, String> {
        // SAFETY: the mapping is only read. The app replaces the file by renaming a new one over
        // it (a new inode), never by writing into it, so the mapped bytes don't change under us.
        let reader = unsafe { maxminddb::Reader::open_mmap(path) }.map_err(|e| format!("the city list can't be read: {e}"))?;
        let kind = reader.metadata().database_type.clone();
        if !kind.to_ascii_lowercase().contains("city") {
            return Err(format!("that file is a \"{}\" list, not a city list", kind.chars().take(40).collect::<String>()));
        }
        let month = month_of(reader.metadata().build_epoch);
        let db = CityDb { reader, month };
        // One lookup must decode: a file cut short opens but fails here.
        db.reader.lookup("8.8.8.8".parse().expect("an address")).map_err(|e| format!("the city list is damaged: {e}"))?.decode::<CityRecord>().map_err(|e| format!("the city list is damaged: {e}"))?;
        Ok(db)
    }

    /// Where the list places `ip`; None when it has nothing for it.
    pub fn place_of(&self, ip: IpAddr) -> Option<CityPlace> {
        let ip = match ip {
            IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(IpAddr::V6(v6), IpAddr::V4),
            v4 => v4,
        };
        let rec: CityRecord = self.reader.lookup(ip).ok()?.decode().ok()??;
        let country = rec.country.iso_code.filter(|c| c.len() == 2 && c != "ZZ")?;
        let text = |s: Option<String>| s.map(|t| t.trim().chars().take(80).collect::<String>()).filter(|t| !t.is_empty());
        let coord = |v: Option<f64>, max: f64| v.filter(|x| x.is_finite() && x.abs() <= max);
        let (lat, lon) = (coord(rec.location.latitude, 90.0), coord(rec.location.longitude, 180.0));
        Some(CityPlace {
            continent: rec.continent.code.filter(|c| c.len() == 2).or_else(|| continent_of(&country).map(str::to_string)),
            city: text(rec.city.names.en),
            region: text(rec.subdivisions.into_iter().next().and_then(|s| s.names.en)),
            // Both or neither: half a position is none.
            lat: lat.filter(|_| lon.is_some()),
            lon: lon.filter(|_| lat.is_some()),
            country,
        })
    }
}

/// The month of the bundled list ("2026-12"), for the credit line.
pub fn data_month() -> String {
    layout().map(|l| l.month.clone()).unwrap_or_default()
}

/// The country `ip` is listed in, as its two-letter code; None when the list doesn't say (an
/// unassigned or private address, or the table can't be read).
pub fn country_of(ip: IpAddr) -> Option<String> {
    let l = layout()?;
    let ip = match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(IpAddr::V6(v6), IpAddr::V4),
        v4 => v4,
    };
    let code_index = match ip {
        IpAddr::V4(a) => {
            if a.is_private() || a.is_loopback() || a.is_link_local() || a.is_unspecified() {
                return None;
            }
            let s = l.v4_starts;
            let i = range_of(l.v4_codes.len(), u64::from(u32::from(a)), |i| u64::from(u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]])))?;
            l.v4_codes[i]
        }
        IpAddr::V6(a) => {
            if a.is_loopback() || a.is_unspecified() || (a.segments()[0] & 0xfe00) == 0xfc00 || (a.segments()[0] & 0xffc0) == 0xfe80 {
                return None;
            }
            let top = (u128::from(a) >> 64) as u64;
            let s = l.v6_starts;
            let i = range_of(l.v6_codes.len(), top, |i| {
                let b = &s[8 * i..8 * i + 8];
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })?;
            l.v6_codes[i]
        }
    } as usize;
    let cc = l.codes.get(2 * code_index..2 * code_index + 2)?;
    (cc != b"ZZ").then(|| String::from_utf8_lossy(cc).into_owned())
}

/// The continent a country code belongs to, as a two-letter code: AF Africa, AN Antarctica, AS
/// Asia, EU Europe, NA North America, OC Oceania, SA South America. None for a code that names no
/// one country (the list's "EU" and "AP" for addresses it can only place in a region are mapped;
/// anything else unknown is None).
pub fn continent_of(country: &str) -> Option<&'static str> {
    const BY_CONTINENT: [(&str, &str); 7] = [
        ("AF", "DZ AO BJ BW BF BI CV CM CF TD KM CD CG CI DJ EG GQ ER SZ ET GA GM GH GN GW KE LS LR LY MG MW ML MR MU YT MA MZ NA NE NG RE RW SH ST SN SC SL SO ZA SS SD TZ TG TN UG EH ZM ZW"),
        ("AN", "AQ BV GS HM TF"),
        ("AS", "AF AM AZ BH BD BT BN KH CN GE HK IN ID IR IQ IL JP JO KZ KW KG LA LB MO MY MV MN MM NP KP OM PK PS PH QA SA SG KR LK SY TW TJ TH TL TR TM AE UZ VN YE IO CX CC AP"),
        ("EU", "AX AL AD AT BY BE BA BG HR CY CZ DK EE FO FI FR DE GI GR GG VA HU IS IE IM IT JE XK LV LI LT LU MT MD MC ME NL MK NO PL PT RO RU SM RS SK SI ES SJ SE CH UA GB EU"),
        ("NA", "AI AG AW BS BB BZ BM BQ VG CA KY CR CU CW DM DO SV GL GD GP GT HT HN JM MQ MX MS NI PA PR BL KN LC MF PM VC SX TT TC US VI"),
        ("OC", "AS AU CK FJ PF GU KI MH FM NR NC NZ NU NF MP PW PG PN WS SB TK TO TV UM VU WF"),
        ("SA", "AR BO BR CL CO EC FK GF GY PY PE SR UY VE"),
    ];
    let cc = country.trim().to_ascii_uppercase();
    if cc.len() != 2 {
        return None;
    }
    BY_CONTINENT.iter().find(|(_, list)| list.split(' ').any(|c| c == cc)).map(|(k, _)| *k)
}

/// Every country code in the bundled list (tests check each has a continent).
#[cfg(test)]
fn listed_codes() -> Vec<String> {
    layout().map(|l| l.codes.chunks(2).map(|c| String::from_utf8_lossy(c).into_owned()).collect()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// By hand, with the real file: `CITY_MMDB=/path/to/dbip-city-lite.mmdb cargo test shape_of -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs the City Lite file"]
    fn shape_of_a_city_record() {
        let path = std::env::var("CITY_MMDB").expect("CITY_MMDB");
        let reader = maxminddb::Reader::open_readfile(path).unwrap();
        eprintln!("metadata: type={} version={} build_epoch={} nodes={}", reader.metadata().database_type, reader.metadata().ip_version, reader.metadata().build_epoch, reader.metadata().node_count);
        for ip in ["8.8.8.8", "49.36.7.9", "2a00:1450:4001:81b::200e", "193.0.6.139", "10.0.0.1"] {
            let r = reader.lookup(ip.parse().unwrap()).unwrap();
            let v: Option<serde_json::Value> = r.decode().unwrap();
            eprintln!("{ip}: {}", v.map(|v| v.to_string()).unwrap_or_else(|| "no data".into()));
        }
    }

    fn cc(ip: &str) -> Option<String> {
        country_of(ip.parse().unwrap())
    }

    #[test]
    fn a_lists_month_comes_from_its_build_time() {
        assert_eq!(month_of(0), "1970-01");
        assert_eq!(month_of(1_796_092_966), "2026-12", "the December 2026 City Lite list");
        assert_eq!(month_of(951_782_400), "2000-02", "29 Feb 2000");
        assert_eq!(month_of(1_709_251_199), "2024-02", "the last second of February in a leap year");
        assert_eq!(month_of(1_709_251_200), "2024-03");
        assert_eq!(month_of(1_735_689_600), "2025-01");
    }

    /// How the Network screen's dotted world map was made until 18 Dec 2026: every 3-degree cell with
    /// a city in it was a dot. The map is now a real land mask from Natural Earth's outline, made by
    /// `desktop/make-worldmap.py` (see `desktop/ui/app/worldmap.js`); this is kept for a map of where
    /// the list's cities are, should one be wanted. By hand:
    /// `CITY_MMDB=… LAND_OUT=/path/land.txt cargo test land_mask -- --ignored`, then paste the rows
    /// into desktop/ui/app/worldmap.js.
    #[test]
    #[ignore = "needs the City Lite file"]
    fn land_mask_from_the_city_list() {
        let path = std::env::var("CITY_MMDB").expect("CITY_MMDB");
        let out = std::env::var("LAND_OUT").expect("LAND_OUT");
        let reader = maxminddb::Reader::open_readfile(path).unwrap();
        const COLS: usize = 120; // 3 degrees each
        const TOP: f64 = 75.0; // rows run from 75 N down to 57 S
        const ROWS: usize = 44;
        let mut hits = vec![0u32; COLS * ROWS];
        for item in reader.networks(Default::default()).unwrap() {
            let Ok(item) = item else { continue };
            let Ok(Some(loc)) = item.decode_path::<f64>(&maxminddb::path!["location", "latitude"]) else { continue };
            let Ok(Some(lon)) = item.decode_path::<f64>(&maxminddb::path!["location", "longitude"]) else { continue };
            let (row, col) = (((TOP - loc) / 3.0).floor(), ((lon + 180.0) / 3.0).floor());
            if row >= 0.0 && (row as usize) < ROWS && col >= 0.0 && (col as usize) < COLS {
                hits[row as usize * COLS + col as usize] += 1;
            }
        }
        let rows: Vec<String> = (0..ROWS).map(|r| (0..COLS).map(|c| if hits[r * COLS + c] > 0 { '1' } else { '0' }).collect()).collect();
        std::fs::write(&out, rows.join("\n")).unwrap();
        let land = hits.iter().filter(|h| **h > 0).count();
        eprintln!("{land} of {} cells have a city", COLS * ROWS);
        assert!(land > 600 && land < 3500, "{land}");
    }

    /// With the real City Lite file (by hand: `CITY_MMDB=… cargo test the_city_list -- --ignored`).
    #[test]
    #[ignore = "needs the City Lite file"]
    fn the_city_list_places_addresses_to_the_city() {
        let path = std::path::PathBuf::from(std::env::var("CITY_MMDB").expect("CITY_MMDB"));
        let db = CityDb::open(&path).unwrap();
        assert!(db.month.starts_with("20"), "{}", db.month);
        let at = |ip: &str| db.place_of(ip.parse().unwrap());
        let g = at("8.8.8.8").unwrap();
        assert_eq!((g.country.as_str(), g.continent.as_deref(), g.city.as_deref(), g.region.as_deref()), ("US", Some("NA"), Some("Mountain View"), Some("California")));
        assert!((g.lat.unwrap() - 37.4).abs() < 1.0 && (g.lon.unwrap() + 122.1).abs() < 1.0);
        let f = at("2a00:1450:4001:81b::200e").unwrap();
        assert_eq!((f.country.as_str(), f.city.as_deref()), ("DE", Some("Frankfurt am Main")));
        assert_eq!(at("::ffff:8.8.8.8").unwrap().country, "US");
        for none in ["10.0.0.1", "192.168.1.5", "127.0.0.1", "::1"] {
            assert_eq!(at(none), None, "{none}");
        }
        // The country it gives agrees with the bundled country table for these.
        for ip in ["8.8.8.8", "193.0.6.139", "1.0.0.1"] {
            assert_eq!(at(ip).map(|p| p.country), country_of(ip.parse().unwrap()), "{ip}");
        }
        // A file that isn't a city list, or isn't a list at all, is refused.
        let dir = tempfile::tempdir().unwrap();
        let junk = dir.path().join("junk.mmdb");
        std::fs::write(&junk, b"not a database").unwrap();
        assert!(CityDb::open(&junk).is_err());
        let cut = dir.path().join("cut.mmdb");
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
        assert!(CityDb::open(&cut).is_err(), "half a file is refused");
    }

    #[test]
    fn the_bundled_list_reads_and_places_well_known_addresses() {
        let l = layout().expect("the table reads");
        assert!(l.month.starts_with("20"), "{}", l.month);
        assert!(l.v4_codes.len() > 100_000 && l.v6_codes.len() > 100_000);
        // Public resolvers and registries whose country is a matter of record.
        assert_eq!(cc("8.8.8.8").as_deref(), Some("US"));
        // (An anycast address has no one country: the list puts Google's IPv6 resolver in Canada.
        // A range it lists whole, in one place, is the fair test.)
        assert_eq!(cc("2a00:1450:4001:81b::200e").as_deref(), Some("DE"), "2a00:1450:4001::/48");
        assert_eq!(cc("2a00:1450:4001::").as_deref(), Some("DE"), "the first address of a range");
        assert_eq!(cc("2a00:1450:4001:ffff:ffff:ffff:ffff:ffff").as_deref(), Some("DE"), "and the last");
        assert_eq!(cc("1.0.0.1").as_deref(), Some("AU"), "APNIC's 1.0.0.0/24");
        assert_eq!(cc("193.0.6.139").as_deref(), Some("NL"), "RIPE NCC, Amsterdam");
        assert_eq!(cc("::ffff:8.8.8.8").as_deref(), Some("US"), "an IPv4 address written as IPv6");
        // Nothing to say about addresses that aren't on the internet, or aren't assigned.
        for private in ["10.1.2.3", "192.168.1.5", "172.16.0.1", "127.0.0.1", "169.254.1.1", "0.0.0.0", "::1", "fe80::1", "fd00::1", "::"] {
            assert_eq!(cc(private), None, "{private}");
        }
        assert_eq!(cc("255.255.255.255"), None);
        // The first and last addresses of the space don't fall off the table.
        assert_eq!(cc("0.0.0.1"), None);
        let _ = cc("ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff");
    }

    #[test]
    fn every_listed_country_has_a_continent() {
        let missing: Vec<String> = listed_codes().into_iter().filter(|c| c != "ZZ" && continent_of(c).is_none()).collect();
        assert!(missing.is_empty(), "no continent for {missing:?}");
        assert_eq!(continent_of("IN"), Some("AS"));
        assert_eq!(continent_of("de"), Some("EU"));
        assert_eq!(continent_of("US"), Some("NA"));
        assert_eq!(continent_of("BR"), Some("SA"));
        assert_eq!(continent_of("NG"), Some("AF"));
        assert_eq!(continent_of("NZ"), Some("OC"));
        assert_eq!(continent_of("ZZ"), None);
        assert_eq!(continent_of("India"), None);
        // No code is listed under two continents.
        for c in listed_codes() {
            let n = ["AF", "AN", "AS", "EU", "NA", "OC", "SA"].iter().filter(|k| continent_of(&c) == Some(**k)).count();
            assert!(n <= 1, "{c}");
        }
    }

    #[test]
    fn the_range_search_takes_the_last_range_at_or_before_the_key() {
        let starts = [0u64, 10, 20, 30];
        let at = |i: usize| starts[i];
        assert_eq!(range_of(4, 0, at), Some(0));
        assert_eq!(range_of(4, 9, at), Some(0));
        assert_eq!(range_of(4, 10, at), Some(1));
        assert_eq!(range_of(4, 29, at), Some(2));
        assert_eq!(range_of(4, u64::MAX, at), Some(3));
        assert_eq!(range_of(0, 5, at), None);
        assert_eq!(range_of(3, 5, |i| [6u64, 7, 8][i]), None, "before the first range");
    }
}
