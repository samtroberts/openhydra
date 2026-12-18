#!/usr/bin/env python3
"""Build the compact IP-to-country table the desktop app bundles for the Network view.

Input:  DB-IP's free "IP to Country Lite" CSV (https://db-ip.com/db/download/ip-to-country-lite),
        licensed CC BY 4.0: rows of `first_ip,last_ip,country_code`, IPv4 then IPv6, covering the
        whole address space (ZZ where nothing is assigned).
Output: desktop/src-tauri/data/ip-country.bin, read by desktop/src-tauri/src/geo.rs.

    python3 ops/geo/build_ip_country.py dbip-country-lite-YYYY-MM.csv [out.bin]

Layout (little-endian):
    8 bytes   magic "OHIPCC1\\n"
    8 bytes   the data's month, ASCII "YYYY-MM" + NUL
    u32       number of country codes, then that many 2-byte ASCII codes (index 0 is "ZZ": unknown)
    u32       number of IPv4 ranges, then their first addresses (u32 each), then their codes' indexes (u8 each)
    u32       number of IPv6 ranges, then the top 64 bits of their first addresses (u64 each), then indexes (u8 each)

A range runs from its first address to the next range's. Neighbouring ranges of one country are
merged. IPv6 is kept to the first 64 bits: the list never splits a /64 between countries in a way
that matters for a country lookup, and a finer range keeps the last country listed for its /64.
"""
import csv, ipaddress, re, struct, sys

def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "desktop/src-tauri/data/ip-country.bin"
    month = (re.search(r"(\d{4}-\d{2})", src) or [None, "0000-00"])[1]
    codes = ["ZZ"]
    index = {"ZZ": 0}
    v4, v6 = [], []
    for first, _last, cc in csv.reader(open(src, newline="")):
        cc = cc.strip().upper()
        if not re.fullmatch(r"[A-Z]{2}", cc):
            raise SystemExit(f"unexpected country code {cc!r}")
        if cc not in index:
            index[cc] = len(codes)
            codes.append(cc)
        ip = ipaddress.ip_address(first)
        if ip.version == 4:
            v4.append((int(ip), index[cc]))
        else:
            v6.append((int(ip) >> 64, index[cc]))
    if len(codes) > 255:
        raise SystemExit("more than 255 country codes: the index no longer fits a byte")

    def merged(rows):
        rows.sort(key=lambda r: r[0])
        outr = []
        for start, cc in rows:
            if outr and outr[-1][0] == start:
                outr[-1] = (start, cc)          # a finer split of one /64: keep the last
            elif not outr or outr[-1][1] != cc:
                outr.append((start, cc))
        return outr

    v4, v6 = merged(v4), merged(v6)
    if v4[0][0] != 0 or v6[0][0] != 0:
        raise SystemExit("the list doesn't start at address zero")
    with open(out, "wb") as f:
        f.write(b"OHIPCC1\n")
        f.write(month.encode("ascii")[:7].ljust(8, b"\0"))
        f.write(struct.pack("<I", len(codes)))
        f.write("".join(codes).encode("ascii"))
        for rows, fmt in ((v4, "<I"), (v6, "<Q")):
            f.write(struct.pack("<I", len(rows)))
            f.write(b"".join(struct.pack(fmt, s) for s, _ in rows))
            f.write(bytes(c for _, c in rows))
    print(f"{out}: {len(codes)} countries, {len(v4)} IPv4 ranges, {len(v6)} IPv6 ranges, data of {month}")

if __name__ == "__main__":
    main()
