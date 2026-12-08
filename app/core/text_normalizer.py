"""
Indonesian Number, Currency, Date, Time, Unit & Symbol Normalizer for VoxCPM2.

VoxCPM2 natively handles multilingual text (30 languages) well, but raw digits
and numeric formatting (e.g. "Rp 150.000", "2026", "12,5%", "08:30 WIB", "48kHz",
"0812-3456-7890") can be mispronounced in Bahasa Indonesia. This module converts
Indonesian numeric expressions into natural spoken Bahasa Indonesia words while
leaving pure English or non-Latin texts untouched.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Indonesian number-to-words converter
# ---------------------------------------------------------------------------
_ID_UNITS = (
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
    "sepuluh",
    "sebelas",
)

_ID_MONTHS: Dict[int, str] = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}


def int_to_indonesian(n: int) -> str:
    """Convert an integer into natural Bahasa Indonesia words."""
    if n < 0:
        return f"minus {int_to_indonesian(-n)}"
    if n < 12:
        return _ID_UNITS[n]
    if n < 20:
        return f"{_ID_UNITS[n - 10]} belas"
    if n < 100:
        tens, rem = divmod(n, 10)
        base = f"{_ID_UNITS[tens]} puluh"
        return f"{base} {_ID_UNITS[rem]}" if rem else base
    if n < 200:
        rem = n - 100
        return f"seratus {int_to_indonesian(rem)}" if rem else "seratus"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_ID_UNITS[hundreds]} ratus"
        return f"{base} {int_to_indonesian(rem)}" if rem else base
    if n < 2000:
        rem = n - 1000
        return f"seribu {int_to_indonesian(rem)}" if rem else "seribu"

    scales = (
        (10**15, "kuadriliun"),
        (10**12, "triliun"),
        (10**9, "miliar"),
        (10**6, "juta"),
        (10**3, "ribu"),
    )
    for divisor, name in scales:
        if n >= divisor:
            lead, rem = divmod(n, divisor)
            prefix = f"se{name}" if (divisor == 1000 and lead == 1) else f"{int_to_indonesian(lead)} {name}"
            return f"{prefix} {int_to_indonesian(rem)}" if rem else prefix
    return str(n)


def digits_to_indonesian(digit_str: str) -> str:
    """Read digits individually (e.g. '05' -> 'nol lima', '14' -> 'satu empat')."""
    return " ".join(_ID_UNITS[int(ch)] for ch in digit_str if ch.isdigit())


def parse_number_parts(raw: str, *, prefer_en_format: bool = False) -> Tuple[Optional[int], Optional[str]]:
    """
    Parse a formatted numeric string into `(integer_value, decimal_digit_str_or_None)`.

    Handles Indonesian style (`150.000`, `1.250.000,50`, `3,14`) and English style
    (`1,500`, `19.99`, `1,250.50`) cleanly.
    """
    s = raw.strip().replace(" ", "")
    if not s:
        return None, None

    sign = -1 if s.startswith("-") else 1
    if s[0] in "+-":
        s = s[1:]
    if not s or not any(ch.isdigit() for ch in s):
        return None, None

    int_part = s
    dec_part: Optional[str] = None

    has_dot = "." in s
    has_comma = "," in s

    if has_dot and has_comma:
        if s.rfind(",") > s.rfind("."):
            int_raw, dec_part = s.rsplit(",", 1)
            int_part = int_raw.replace(".", "")
        else:
            int_raw, dec_part = s.rsplit(".", 1)
            int_part = int_raw.replace(",", "")
    elif has_dot:
        parts = s.split(".")
        if len(parts) > 2:
            if all(len(p) == 3 and p.isdigit() for p in parts[1:]):
                int_part = "".join(parts)
            else:
                return None, None
        else:
            left, right = parts
            if not prefer_en_format and len(right) == 3 and left.isdigit() and left != "0":
                int_part = left + right
            else:
                int_part, dec_part = left, right
    elif has_comma:
        parts = s.split(",")
        if len(parts) > 2:
            if all(len(p) == 3 and p.isdigit() for p in parts[1:]):
                int_part = "".join(parts)
            else:
                return None, None
        else:
            left, right = parts
            if prefer_en_format and len(right) == 3 and left.isdigit() and left != "0":
                int_part = left + right
            else:
                int_part, dec_part = left, right

    if not int_part.isdigit():
        return None, None
    if dec_part is not None and not dec_part.isdigit():
        return None, None

    val = sign * int(int_part)
    return val, dec_part


def number_str_to_indonesian(raw: str, *, prefer_en_format: bool = False) -> str:
    int_val, dec_part = parse_number_parts(raw, prefer_en_format=prefer_en_format)
    if int_val is None:
        return raw
    base = int_to_indonesian(int_val)
    if dec_part:
        if len(dec_part) == 1:
            return f"{base} koma {_ID_UNITS[int(dec_part)]}"
        return f"{base} koma {digits_to_indonesian(dec_part)}"
    return base


# ---------------------------------------------------------------------------
# Currency, date, phone, percentage, temperature, time, units, versions, ranges
# ---------------------------------------------------------------------------
_CURRENCY_SPECS: Dict[str, Tuple[str, Optional[str], bool]] = {
    "rp": ("rupiah", None, False),
    "idr": ("rupiah", None, False),
    "us$": ("dolar Amerika", "sen", True),
    "usd": ("dolar Amerika", "sen", True),
    "s$": ("dolar Singapura", "sen", True),
    "sgd": ("dolar Singapura", "sen", True),
    "a$": ("dolar Australia", "sen", True),
    "aud": ("dolar Australia", "sen", True),
    "hk$": ("dolar Hong Kong", "sen", True),
    "hkd": ("dolar Hong Kong", "sen", True),
    "$": ("dolar", "sen", True),
    "€": ("euro", "sen", True),
    "eur": ("euro", "sen", True),
    "£": ("poundsterling", "pens", True),
    "gbp": ("poundsterling", "pens", True),
    "¥": ("yen", None, True),
    "jpy": ("yen", None, True),
    "cny": ("yuan", None, True),
    "rmb": ("yuan", None, True),
    "₩": ("won", None, True),
    "krw": ("won", None, True),
    "₹": ("rupee", None, True),
    "inr": ("rupee", None, True),
    "฿": ("baht", None, True),
    "thb": ("baht", None, True),
    "rm": ("ringgit", "sen", False),
    "myr": ("ringgit", "sen", False),
    "sar": ("riyal", None, True),
    "aed": ("dirham", None, True),
    "chf": ("franc Swiss", None, True),
    "₿": ("bitkoin", None, True),
    "btc": ("bitkoin", None, True),
}

_SCALE_SUFFIX_MAP: Dict[str, str] = {
    "rb": "ribu",
    "ribu": "ribu",
    "k": "ribu",
    "jt": "juta",
    "juta": "juta",
    "m": "juta",
    "miliar": "miliar",
    "milyar": "miliar",
    "b": "miliar",
    "bn": "miliar",
    "t": "triliun",
    "triliun": "triliun",
}

_NUM_TOKEN = r"\d(?:[\d.,]*\d)?"

_CURRENCY_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(Rp\.?|IDR|US\$|USD|S\$|SGD|A\$|AUD|HK\$|HKD|EUR|GBP|JPY|CNY|RMB|KRW|INR|THB|MYR|SAR|AED|CHF|BTC|RM|\$|€|£|¥|₩|₹|฿|₿)"
    r"\s*"
    rf"({_NUM_TOKEN})"
    r"(?:\s*(rb|ribu|jt|juta|miliar|milyar|triliun|bn|k|K|m|M|b|B|t|T)\b)?",
    re.IGNORECASE,
)

_CURRENCY_SUFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    rf"({_NUM_TOKEN})"
    r"(?:\s*(rb|ribu|jt|juta|miliar|milyar|triliun|bn|k|K|m|M|b|B|t|T))?"
    r"\s*"
    r"(IDR|USD|SGD|AUD|HKD|EUR|GBP|JPY|CNY|RMB|KRW|INR|THB|MYR|SAR|AED|CHF|BTC|€|£|¥|₩|₹|฿|₿)"
    r"(?![A-Za-z0-9])",
)

# Indonesian phone numbers (e.g. 0812-3456-7890, +62 812-3456-7890, 081234567890)
_ID_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\+62[\s-]?8\d{2}[\s-]?\d{3,4}[\s-]?\d{3,5}|0\d{2,3}(?:[\s-]\d{3,4}){2}|08\d{8,11})(?![A-Za-z0-9])"
)

# Dates DD/MM/YYYY or DD-MM-YYYY (e.g. 17/08/1945, 08/12/2026)
_DATE_DMY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<d>0?[1-9]|[12]\d|3[01])([/-])(?P<m>0?[1-9]|1[0-2])\2(?P<y>(?:19|20)\d{2})(?![A-Za-z0-9])"
)

_PERCENT_RE = re.compile(rf"(?<![A-Za-z0-9])(-?{_NUM_TOKEN})\s*%")
_TEMP_RE = re.compile(rf"(?<![A-Za-z0-9])(-?{_NUM_TOKEN})\s*°\s*([CcFfKk])(?![A-Za-z])")
_TIME_RE = re.compile(
    r"(?:(?P<prefix>\b(?:pukul|jam))\s+)?(?<!\d)(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?:\s*(?P<tz>WIB|WITA|WIT|AM|PM))?\b",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"\b([vV])(\d+(?:\.\d+)+)\b")
_SEMVER_RE = re.compile(r"(?<!\d)(\d+\.\d+\.\d+(?:\.\d+)*)(?!\d)")
_ORDINAL_ID_RE = re.compile(r"\bke-(\d+)\b", re.IGNORECASE)
_NUM_RANGE_RE = re.compile(rf"(?<![A-Za-z0-9.,])({_NUM_TOKEN})\s*[–—-]\s*({_NUM_TOKEN})(?![A-Za-z0-9.,])")
_APPROX_NUM_RE = re.compile(rf"~\s*({_NUM_TOKEN})")

_UNIT_MAP: Dict[str, str] = {
    "km/jam": "kilometer per jam",
    "km/h": "kilometer per jam",
    "m/s": "meter per detik",
    "mbps": "megabit per detik",
    "kbps": "kilobit per detik",
    "gbps": "gigabit per detik",
    "khz": "kilohertz",
    "mhz": "megahertz",
    "ghz": "gigahertz",
    "hz": "hertz",
    "tb": "terabait",
    "gb": "gigabait",
    "mb": "megabait",
    "kb": "kilobait",
    "ms": "milidetik",
    "kg": "kilogram",
    "mg": "miligram",
    "gr": "gram",
    "km": "kilometer",
    "cm": "sentimeter",
    "mm": "milimeter",
    "ml": "mililiter",
    "dl": "desiliter",
    "mah": "miliamper jam",
    "kwh": "kilowat jam",
    "kw": "kilowat",
    "mw": "megawat",
    "fps": "frame per detik",
    "rpm": "ar pi em",
    "px": "piksel",
    "db": "desibel",
    "dbfs": "desibel",
}

_UNIT_KEYS_SORTED = sorted(_UNIT_MAP.keys(), key=len, reverse=True)
_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(-?{_NUM_TOKEN})\s*("
    + "|".join(re.escape(k) for k in _UNIT_KEYS_SORTED)
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Standalone bare number (after currencies/phones/dates/percentages/units/versions/ranges/times)
_BARE_NUMBER_RE = re.compile(rf"(?<![A-Za-z0-9])(-?{_NUM_TOKEN})(?![A-Za-z0-9])")


def _format_currency(sym_raw: str, num_raw: str, scale_raw: Optional[str]) -> str:
    sym_key = sym_raw.rstrip(".").lower()
    spec = _CURRENCY_SPECS.get(sym_key)
    if spec is None:
        return f"{sym_raw} {num_raw}"
    curr_name, subunit, prefer_en = spec

    scale_word = ""
    if scale_raw:
        sl = scale_raw.lower()
        if sl == "m":
            scale_word = "miliar" if sym_key in {"rp", "idr"} else "juta"
        else:
            scale_word = _SCALE_SUFFIX_MAP.get(sl, "")

    int_val, dec_part = parse_number_parts(num_raw, prefer_en_format=prefer_en)
    if int_val is None:
        return f"{sym_raw} {num_raw}"

    if scale_word:
        if dec_part and set(dec_part) != {"0"}:
            dec_clean = dec_part.rstrip("0")
            num_words = (
                f"{int_to_indonesian(int_val)} koma "
                f"{_ID_UNITS[int(dec_clean)] if len(dec_clean) == 1 else digits_to_indonesian(dec_clean)}"
            )
        else:
            num_words = int_to_indonesian(int_val)
        return f"{num_words} {scale_word} {curr_name}"

    if dec_part is not None:
        if set(dec_part) == {"0"}:
            return f"{int_to_indonesian(int_val)} {curr_name}"
        if subunit and len(dec_part) == 2:
            cents = int(dec_part)
            return f"{int_to_indonesian(int_val)} {curr_name} {int_to_indonesian(cents)} {subunit}"
        dec_words = _ID_UNITS[int(dec_part)] if len(dec_part) == 1 else digits_to_indonesian(dec_part)
        return f"{int_to_indonesian(int_val)} koma {dec_words} {curr_name}"

    return f"{int_to_indonesian(int_val)} {curr_name}"


def normalize_numbers_and_symbols_id(text: str) -> str:
    """Normalize currencies, dates, phones, numbers, percentages, times, units, and symbols into spoken Bahasa Indonesia."""
    out = text

    # 1. Currency prefix (Rp. 150.000, $10, US$19.99, €25, Rp 1,5jt, ...)
    def _sub_curr_prefix(m: re.Match[str]) -> str:
        sym, num, scale = m.group(1), m.group(2), m.group(3)
        if sym.lower() == "rm" and sym != "RM":
            return m.group(0)
        return _format_currency(sym, num, scale)

    out = _CURRENCY_PREFIX_RE.sub(_sub_curr_prefix, out)

    # 2. Currency suffix (100 USD, 150.000 IDR, 25€)
    out = _CURRENCY_SUFFIX_RE.sub(
        lambda m: _format_currency(m.group(3), m.group(1), m.group(2)),
        out,
    )

    # 3. Indonesian phone numbers (0812-3456-7890, +62 812-3456-7890)
    def _sub_phone(m: re.Match[str]) -> str:
        raw = m.group(0)
        prefix = "plus " if raw.startswith("+") else ""
        groups = [g for g in re.split(r"[\s-]+", raw.lstrip("+")) if g]
        if len(groups) > 1:
            spoken = ", ".join(digits_to_indonesian(g) for g in groups)
        else:
            spoken = digits_to_indonesian(groups[0])
        return f"{prefix}{spoken}"

    out = _ID_PHONE_RE.sub(_sub_phone, out)

    # 4. Dates DD/MM/YYYY or DD-MM-YYYY
    def _sub_date(m: re.Match[str]) -> str:
        day = int(m.group("d"))
        month = int(m.group("m"))
        year = int(m.group("y"))
        month_name = _ID_MONTHS.get(month, int_to_indonesian(month))
        return f"{int_to_indonesian(day)} {month_name} {int_to_indonesian(year)}"

    out = _DATE_DMY_RE.sub(_sub_date, out)

    # 5. Temperatures (36,5°C)
    def _sub_temp(m: re.Match[str]) -> str:
        val = number_str_to_indonesian(m.group(1))
        unit = {"c": "derajat celsius", "f": "derajat fahrenheit", "k": "kelvin"}[m.group(2).lower()]
        return f"{val} {unit}"

    out = _TEMP_RE.sub(_sub_temp, out)

    # 6. Percentages (25%, 12,5%)
    out = _PERCENT_RE.sub(lambda m: f"{number_str_to_indonesian(m.group(1))} persen", out)

    # 7. Times (08:30 WIB, pukul 14:00)
    def _sub_time(m: re.Match[str]) -> str:
        prefix = (m.group("prefix") or "").strip()
        hour = int(m.group("h"))
        minute = int(m.group("m"))
        tz = (m.group("tz") or "").strip()
        tz_map = {"wib": "we i be", "wita": "wita", "wit": "we i te", "am": "e em", "pm": "pi em"}
        tz_spoken = tz_map.get(tz.lower(), tz) if tz else ""
        if minute == 0:
            time_spoken = f"{int_to_indonesian(hour)} tepat" if prefix else int_to_indonesian(hour)
        else:
            time_spoken = f"{int_to_indonesian(hour)} lewat {int_to_indonesian(minute)}"
        parts = [p for p in (prefix, time_spoken, tz_spoken) if p]
        return " ".join(parts)

    out = _TIME_RE.sub(_sub_time, out)

    # 8. Version strings (v2.1, 0.1.7)
    def _sub_version(m: re.Match[str]) -> str:
        nums = " titik ".join(int_to_indonesian(int(p)) for p in m.group(2).split("."))
        return f"versi {nums}"

    out = _VERSION_RE.sub(_sub_version, out)
    out = re.sub(r"\bversi\s+versi\b", "versi", out, flags=re.IGNORECASE)
    out = _SEMVER_RE.sub(
        lambda m: " titik ".join(int_to_indonesian(int(p)) for p in m.group(1).split(".")),
        out,
    )

    # 9. Ordinals (ke-1, ke-25)
    out = _ORDINAL_ID_RE.sub(lambda m: f"ke {int_to_indonesian(int(m.group(1)))}", out)

    # 10. Units (100 km/jam, 16 GB, 48 kHz, 150 ms)
    def _sub_unit(m: re.Match[str]) -> str:
        num_spoken = number_str_to_indonesian(m.group(1))
        unit_spoken = _UNIT_MAP[m.group(2).lower()]
        return f"{num_spoken} {unit_spoken}"

    out = _UNIT_RE.sub(_sub_unit, out)

    # 11. Approximate tilde (~10 -> sekitar sepuluh)
    out = _APPROX_NUM_RE.sub(lambda m: f"sekitar {number_str_to_indonesian(m.group(1))}", out)

    # 12. Numeric ranges (5-10, 2020-2026)
    out = _NUM_RANGE_RE.sub(
        lambda m: f"{number_str_to_indonesian(m.group(1))} sampai {number_str_to_indonesian(m.group(2))}",
        out,
    )

    # 13. Bare numbers (2026, 150.000, 3,14, -5, leading-zero codes like 007)
    def _sub_bare_number(m: re.Match[str]) -> str:
        token = m.group(1)
        trailing = ""
        while token and token[-1] in ".,":
            trailing = token[-1] + trailing
            token = token[:-1]
        if not token:
            return m.group(0)
        # Leading-zero codes of length >= 2 (e.g. "007", "01") -> digit by digit
        if len(token) >= 2 and token.startswith("0") and token.isdigit():
            return digits_to_indonesian(token) + trailing
        return number_str_to_indonesian(token) + trailing

    out = _BARE_NUMBER_RE.sub(_sub_bare_number, out)

    # 14. Common inline symbols
    out = re.sub(r"\s+&\s+", " dan ", out)
    out = re.sub(r"\s+\+\s+", " plus ", out)
    out = re.sub(r"\s+=\s+", " sama dengan ", out)
    out = re.sub(r"\s+×\s+", " kali ", out)
    out = re.sub(r"\s+÷\s+", " bagi ", out)
    out = re.sub(r"\s+/\s+", " atau ", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out


# ---------------------------------------------------------------------------
# Smart Indonesian language detector (avoids altering pure English/CJK texts)
# ---------------------------------------------------------------------------
_NON_LATIN_SCRIPT_RE = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]")

_ID_MARKERS_RE = re.compile(
    r"(?:\bRp\.?\s*\d|\b(?:WIB|WITA|WIT)\b|\bke-\d|\d\s*(?:rb|jt|ribu|juta|miliar|triliun)\b)",
    re.IGNORECASE,
)

_ID_COMMON_WORDS = frozenset(
    {
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
        "adalah", "tidak", "tak", "bukan", "bisa", "dapat", "akan", "sudah", "telah",
        "juga", "atau", "karena", "sebab", "tetapi", "tapi", "namun", "jika", "kalau",
        "agar", "supaya", "bahwa", "saya", "aku", "kami", "kita", "anda", "kamu",
        "mereka", "dia", "beliau", "sangat", "lebih", "paling", "semua", "semuanya",
        "selamat", "halo", "terima", "kasih", "hasil", "suara", "bahasa", "indonesia",
        "menggunakan", "lewat", "sebagai", "seperti", "harga", "total", "diskon",
        "tahun", "bulan", "hari", "jam", "pukul", "tanggal", "suhu", "persen",
        "rupiah", "nomor", "hubungi", "sekitar", "sampai", "hingga", "hanya",
        "adalah", "menjadi", "memiliki", "dalam", "oleh", "antara", "serta", "masih",
        "baru", "lama", "besar", "kecil", "banyak", "sedikit", "pagi", "siang",
        "sore", "malam", "sekarang", "besok", "kemarin", "silakan", "mohon", "tolong",
        "selalu", "tetap", "cukup", "kurang", "sesuai", "melalui", "tentang", "saat",
        "ketika", "setelah", "sebelum", "selama", "tanpa", "bagi", "buat", "punya",
        "ada", "tiada", "belum", "pernah", "harus", "wajib", "perlu", "boleh", "mau",
        "ingin", "sedang", "lagi", "saja", "aja", "dong", "nih", "ya", "yuk", "mari",
        "paket", "biaya", "bayar", "saldo", "transaksi", "pesanan", "kirim", "pengiriman",
        "produk", "layanan", "pelanggan", "pengguna", "aplikasi", "sistem", "waktu",
        "menit", "detik", "meter", "kilometer", "kilogram", "liter", "derajat", "tinggi",
        "rendah", "cepat", "lambat", "hangat", "tenang", "adem", "nyaman", "jelas",
        "bagus", "baik", "benar", "salah", "contoh", "pengujian", "uji", "coba",
        "angka", "jumlah", "nilai", "rata", "persentase", "kecepatan", "jarak", "berat",
    }
)

_EN_COMMON_WORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "be", "been", "being", "am",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "can", "could", "may", "might", "must",
        "this", "that", "these", "those", "here", "there", "where", "when",
        "what", "which", "who", "whom", "whose", "why", "how",
        "we", "you", "they", "he", "she", "it", "our", "your", "their", "his", "her", "its",
        "with", "from", "about", "into", "through", "during", "before", "after",
        "between", "without", "because", "while", "although", "however",
        "and", "but", "or", "not", "very", "just", "now", "today", "tomorrow",
        "welcome", "please", "thank", "thanks", "hello", "good", "morning", "everyone",
        "testing", "using", "new", "for", "of", "to", "in", "on", "at", "by", "as",
        "price", "cost", "total", "discount", "percent", "dollars", "year", "time",
    }
)

_ID_MORPH_RE = re.compile(
    r"^(?:me[nmng]?|ber|ter|pe[nmng]?|se|ke|di)[a-z]{3,}|[a-z]{3,}(?:kan|nya|lah|kah|pun|wan|wati)$"
)


def should_normalize_indonesian_numbers(text: str, *, prefer_indonesian: bool = False) -> bool:
    """
    Return True when `text` contains digits/symbols that should be expanded into Bahasa Indonesia.
    Skips pure English and non-Latin script inputs so VoxCPM2's 30-language support stays intact.
    """
    if not text or not re.search(r"[\d%°&+×÷]", text):
        return False

    if _NON_LATIN_SCRIPT_RE.search(text):
        return False

    if _ID_MARKERS_RE.search(text):
        return True

    words = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    if not words:
        return prefer_indonesian

    id_hits = sum(
        1
        for w in words
        if w in _ID_COMMON_WORDS
        or (len(w) >= 5 and _ID_MORPH_RE.match(w) and w not in _EN_COMMON_WORDS)
    )
    en_hits = sum(1 for w in words if w in _EN_COMMON_WORDS)

    if id_hits > 0 and id_hits >= en_hits:
        return True
    if en_hits > id_hits:
        return False
    return prefer_indonesian


def normalize_text_for_voxcpm2(
    text: str,
    *,
    enable_id_numbers: bool = True,
    prefer_indonesian: bool = False,
) -> str:
    """Normalize Indonesian numbers/currencies/dates/times/units when appropriate for VoxCPM2."""
    if not enable_id_numbers:
        return text
    if not should_normalize_indonesian_numbers(text, prefer_indonesian=prefer_indonesian):
        return text
    return normalize_numbers_and_symbols_id(text)
