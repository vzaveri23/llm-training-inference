"""
Transaction string generator for the capstone (decision 0010).

Turns a list of known merchants into realistic, messy card-statement strings
like "SQ *MAYAS TACOS SUNNYVALE CA" or "APPLE PAY AMZN Mktp US 1234", each
labeled with the true merchant and category. Because we generate the strings,
the truth is always known, which is what lets the reward function (step 3)
be computed by code.

Design points
- Pure standard library, deterministic: the same seed always gives the same data.
- Per-merchant generation (generate_for_merchant) so the Spark job can run it
  one merchant per partition and get the same rows as this local script.
- Held-out merchants: ~15% of merchants are chosen by hash and appear ONLY in
  the test_unseen split, so we can measure how the model does on merchants it
  never saw (the long tail).
- Three kinds of rows: real merchants, peer-to-peer transfers, and no-signal
  strings whose correct answer is "unknown".

Run:  python3 txn_generator.py --seed 7 --scale 3 --out data/transactions
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter
from dataclasses import dataclass, field

CATEGORIES = [
    "groceries", "dining", "coffee", "transport", "travel", "subscriptions",
    "shopping", "utilities", "health", "transfers", "unknown",
]
UNKNOWN = "unknown"
UNSEEN_FRACTION = 0.15


@dataclass
class Merchant:
    canonical: str
    category: str
    forms: list            # surface forms that appear in raw strings
    kind: str = "chain"    # chain | local | p2p | no_signal
    online: bool = False   # online-only merchants get no store numbers/prefixes
    rows: tuple = (25, 60) # rows per merchant at scale 1


def _chain(canonical, category, extra=(), online=None, rows=(25, 60)):
    forms = [canonical.upper()] + [f.upper() for f in extra]
    if "'" in canonical:
        forms.append(canonical.upper().replace("'", ""))
    forms = list(dict.fromkeys(forms))
    if online is None:
        online = category == "subscriptions"
    return Merchant(canonical, category, forms, "chain", online, rows)


# (canonical, category, extra surface forms)
_CHAINS = [
    # groceries
    ("Trader Joe's", "groceries", ["TRADER JOE S", "TRADER JOES"]),
    ("Safeway", "groceries", ["SAFEWAY STORE"]),
    ("Costco", "groceries", ["COSTCO WHSE", "COSTCO WHOLESALE"]),
    ("Whole Foods", "groceries", ["WHOLEFDS", "WHOLE FOODS MKT"]),
    ("Apni Mandi", "groceries", []),
    ("Kroger", "groceries", []),
    ("Albertsons", "groceries", []),
    ("Sprouts Farmers Market", "groceries", ["SPROUTS FARMERS MKT", "SPROUTS"]),
    ("Aldi", "groceries", []),
    ("Lucky Supermarkets", "groceries", ["LUCKY STORES"]),
    ("99 Ranch Market", "groceries", ["99 RANCH"]),
    ("Instacart", "groceries", [], True),
    ("H Mart", "groceries", ["HMART"]),
    ("Smart & Final", "groceries", ["SMART AND FINAL"]),
    ("Publix", "groceries", []),
    ("Meijer", "groceries", []),
    # dining
    ("McDonald's", "dining", ["MCDONALD S", "MCDONALDS"]),
    ("Chipotle", "dining", ["CHIPOTLE ONLINE"]),
    ("Chick-fil-A", "dining", ["CHICKFILA"]),
    ("Panda Express", "dining", []),
    ("In-N-Out Burger", "dining", ["IN-N-OUT", "INNOUT BURGER"]),
    ("Subway", "dining", []),
    ("Domino's", "dining", ["DOMINOS", "DOMINO S"]),
    ("Taco Bell", "dining", []),
    ("Panera Bread", "dining", ["PANERA"]),
    ("Shake Shack", "dining", []),
    ("DoorDash", "dining", ["DD *DOORDASH"], True),
    ("Uber Eats", "dining", ["UBER *EATS"], True),
    ("Grubhub", "dining", [], True),
    ("The Cheesecake Factory", "dining", ["CHEESECAKE FACTORY"]),
    ("Olive Garden", "dining", []),
    ("Five Guys", "dining", []),
    ("Sweetgreen", "dining", []),
    ("Wingstop", "dining", []),
    ("Burger King", "dining", []),
    ("Pizza Hut", "dining", []),
    ("KFC", "dining", []),
    ("Popeyes", "dining", []),
    ("Jack in the Box", "dining", []),
    ("Habit Burger", "dining", []),
    # coffee
    ("Starbucks", "coffee", ["SBUX", "STARBUCKS COFFEE"]),
    ("Blue Bottle Coffee", "coffee", ["BLUE BOTTLE", "BLUEBOTTLE"]),
    ("Peet's Coffee", "coffee", ["PEETS COFFEE", "PEET S"]),
    ("Dunkin'", "coffee", ["DUNKIN", "DUNKIN DONUTS"]),
    ("Philz Coffee", "coffee", ["PHILZ"]),
    ("Dutch Bros", "coffee", ["DUTCH BROS COFFEE"]),
    ("Caribou Coffee", "coffee", []),
    ("Tim Hortons", "coffee", []),
    ("Boba Guys", "coffee", []),
    ("Ritual Coffee Roasters", "coffee", ["RITUAL COFFEE"]),
    # transport
    ("Uber", "transport", ["UBER *TRIP", "UBER TRIP"], True),
    ("Lyft", "transport", ["LYFT *RIDE", "LYFT RIDE"], True),
    ("Shell", "transport", ["SHELL OIL", "SHELL SERVICE STATION"]),
    ("Chevron", "transport", []),
    ("Arco", "transport", []),
    ("Exxon Mobil", "transport", ["EXXONMOBIL", "EXXON"]),
    ("Clipper", "transport", ["CLIPPER SYSTEMS"], True),
    ("ParkMobile", "transport", [], True),
    ("Tesla Supercharger", "transport", [], True),
    ("Waymo", "transport", [], True),
    ("Caltrain", "transport", []),
    ("ChargePoint", "transport", [], True),
    # travel
    ("United Airlines", "travel", ["UNITED AIR"], True),
    ("Delta Air Lines", "travel", ["DELTA AIR"], True),
    ("American Airlines", "travel", ["AMERICAN AIR"], True),
    ("Southwest Airlines", "travel", ["SOUTHWES"], True),
    ("Alaska Airlines", "travel", [], True),
    ("JetBlue", "travel", [], True),
    ("Airbnb", "travel", ["AIRBNB * HM"], True),
    ("Hyatt", "travel", ["HYATT HOTELS", "HYATT REGENCY", "HYATT PLACE"]),
    ("Marriott", "travel", ["MARRIOTT HOTELS"]),
    ("Hilton", "travel", ["HILTON HOTELS"]),
    ("Expedia", "travel", [], True),
    ("Booking.com", "travel", [], True),
    ("Hertz", "travel", []),
    ("Enterprise Rent-A-Car", "travel", ["ENTERPRISE RAC"]),
    ("Kayak", "travel", [], True),
    # subscriptions (online)
    ("Netflix", "subscriptions", ["NETFLIX.COM"]),
    ("Spotify", "subscriptions", ["SPOTIFY USA"]),
    ("Apple", "subscriptions", ["APPLE.COM/BILL"]),
    ("Google", "subscriptions", ["GOOGLE *YOUTUBE PREMIUM", "GOOGLE *GOOGLE ONE"]),
    ("Adobe", "subscriptions", ["ADOBE *CREATIVE CLOUD", "ADOBE SYSTEMS"]),
    ("OpenAI", "subscriptions", ["OPENAI *CHATGPT SUBSCR"]),
    ("Disney Plus", "subscriptions", ["DISNEYPLUS"]),
    ("Hulu", "subscriptions", []),
    ("Max", "subscriptions", ["HBO MAX", "MAX.COM"]),
    ("Amazon Prime", "subscriptions", ["AMZN PRIME*", "PRIME VIDEO"]),
    ("New York Times", "subscriptions", ["NYTIMES", "NYTIMES*DIGITAL"]),
    ("Dropbox", "subscriptions", []),
    ("GitHub", "subscriptions", []),
    ("Audible", "subscriptions", ["AUDIBLE*"]),
    ("YouTube TV", "subscriptions", ["YOUTUBETV"]),
    ("Notion", "subscriptions", ["NOTION LABS"]),
    ("Duolingo", "subscriptions", []),
    ("LinkedIn Premium", "subscriptions", ["LINKEDIN PRE*"]),
    # shopping
    ("Amazon", "shopping", ["AMZN MKTP US", "AMAZON.COM", "AMAZON MKTPLACE PMTS"], True),
    ("Target", "shopping", ["TARGET.COM"]),
    ("Walmart", "shopping", ["WM SUPERCENTER", "WAL-MART", "WALMART.COM"]),
    ("Best Buy", "shopping", ["BESTBUYCOM"]),
    ("Home Depot", "shopping", ["THE HOME DEPOT"]),
    ("IKEA", "shopping", ["IKEA US"]),
    ("Nike", "shopping", ["NIKE.COM"]),
    ("Uniqlo", "shopping", []),
    ("Apple Store", "shopping", []),
    ("Etsy", "shopping", ["ETSY.COM"], True),
    ("Lowe's", "shopping", ["LOWES"]),
    ("Macy's", "shopping", ["MACYS"]),
    ("Nordstrom", "shopping", []),
    ("TJ Maxx", "shopping", ["TJMAXX"]),
    ("Ross Stores", "shopping", ["ROSS DRESS FOR LESS"]),
    ("Sephora", "shopping", []),
    ("REI", "shopping", ["REI.COM"]),
    ("eBay", "shopping", []),
    ("Zara", "shopping", []),
    ("H&M", "shopping", ["H AND M"]),
    ("Staples", "shopping", []),
    ("Ulta Beauty", "shopping", ["ULTA"]),
    # utilities
    ("PG&E", "utilities", ["PG&E WEB ONLINE", "PGANDE"], True),
    ("Xfinity", "utilities", ["COMCAST CABLE COMM"], True),
    ("Verizon", "utilities", ["VERIZON WRLS", "VZWRLSS*APOCC VISB"], True),
    ("AT&T", "utilities", ["AT&T*BILL PAYMENT", "ATT*BILL"], True),
    ("T-Mobile", "utilities", ["T-MOBILE*", "TMOBILE"], True),
    ("Spectrum", "utilities", ["CHARTER COMM"], True),
    ("Google Fi", "utilities", ["GOOGLE *FI"], True),
    ("Waste Management", "utilities", ["WASTE MGMT", "WM EZPAY"], True),
    ("Con Edison", "utilities", [], True),
    ("Duke Energy", "utilities", [], True),
    # health
    ("CVS", "health", ["CVS/PHARMACY", "CVS PHARMACY"]),
    ("Walgreens", "health", []),
    ("Planet Fitness", "health", ["PLANET FIT"]),
    ("Kaiser Permanente", "health", ["KAISER FOUNDATION"]),
    ("24 Hour Fitness", "health", []),
    ("Quest Diagnostics", "health", []),
    ("One Medical", "health", ["1LIFE HEALTHCARE"]),
    ("Equinox", "health", []),
    ("Rite Aid", "health", []),
    ("LabCorp", "health", []),
    ("Orangetheory", "health", []),
]

CHAIN_MERCHANTS = [_chain(*c) for c in _CHAINS]
# A bare "GOOGLE", "APPLE" or "MAX" is genuinely ambiguous (Google Fi vs. One,
# Apple subscriptions vs. Store vs. Cash), so only specific forms are generated.
_NO_BARE_FORM = {"Google", "Apple", "Max"}
for _m in CHAIN_MERCHANTS:
    if _m.canonical in _NO_BARE_FORM:
        _m.forms = [f for f in _m.forms if f != _m.canonical.upper()]

# --- peer-to-peer platforms: category "transfers", merchant = the platform ---
P2P_MERCHANTS = [
    Merchant("Venmo", "transfers", ["VENMO"], "p2p", True, (60, 60)),
    Merchant("Zelle", "transfers", ["ZELLE"], "p2p", True, (60, 60)),
    Merchant("Cash App", "transfers", ["CASH APP"], "p2p", True, (60, 60)),
    Merchant("Apple Cash", "transfers", ["APPLE CASH"], "p2p", True, (40, 40)),
]

# --- pseudo-merchant for strings with no real signal: answer is "unknown" ---
NO_SIGNAL = Merchant("unknown", UNKNOWN, ["<none>"], "no_signal", True, (350, 350))

# --- long-tail local businesses, built procedurally with a fixed seed ---
_LOCAL_FIRST = [
    "Maya", "Sam", "Lola", "Ravi", "Nora", "Omar", "Priya", "Leo", "Ines", "Kai",
    "Mei", "Joaquin", "Hana", "Dev", "Tessa", "Amir", "Rosa", "Theo", "Yuki",
    "Nadia", "Marco", "Aisha", "Felix", "Sofia", "Gus", "Lena", "Arjun", "Cleo",
    "Bao", "Mina",
]
_LOCAL_TYPES = {
    "Tacos": "dining", "Pizza": "dining", "Thai Kitchen": "dining",
    "Sushi": "dining", "Deli": "dining", "Bakery": "dining",
    "Burgers": "dining", "Dumplings": "dining", "Cafe": "coffee",
    "Coffee": "coffee", "Espresso": "coffee", "Market": "groceries",
    "Grocery": "groceries", "Produce": "groceries", "Pharmacy": "health",
    "Dental": "health", "Yoga": "health", "Fitness": "health",
    "Parking": "transport", "Taxi": "transport", "Books": "shopping",
    "Hardware": "shopping", "Boutique": "shopping", "Flowers": "shopping",
}


def _build_locals(n=160):
    rng = random.Random(1234)
    combos = [(f, t) for f in _LOCAL_FIRST for t in _LOCAL_TYPES]
    rng.shuffle(combos)
    out = []
    for first, typ in combos[:n]:
        canonical = f"{first}'s {typ}"
        upper = canonical.upper()
        forms = [upper.replace("'", ""), upper.replace("'", " ")]
        out.append(Merchant(canonical, _LOCAL_TYPES[typ], forms, "local", False, (3, 10)))
    return out


LOCAL_MERCHANTS = _build_locals()
ALL_MERCHANTS = CHAIN_MERCHANTS + LOCAL_MERCHANTS + P2P_MERCHANTS + [NO_SIGNAL]

# --- messiness building blocks ---
PROCESSOR_PREFIXES = ["SQ *", "TST* ", "SP ", "PAYPAL *", "PY *", "CKO*"]
WALLET_PREFIXES = ["APPLE PAY ", "APLPAY ", "GOOGLE PAY "]
CITIES = [
    ("SUNNYVALE", "CA"), ("SAN FRANCISCO", "CA"), ("SAN JOSE", "CA"),
    ("FREMONT", "CA"), ("MOUNTAIN VIEW", "CA"), ("OAKLAND", "CA"),
    ("SANTA CLARA", "CA"), ("PALO ALTO", "CA"), ("SEATTLE", "WA"),
    ("AUSTIN", "TX"), ("NEW YORK", "NY"), ("BROOKLYN", "NY"),
    ("CHICAGO", "IL"), ("LOS ANGELES", "CA"), ("DENVER", "CO"),
]
P2P_FIRST = ["ALEX", "SAM", "JORDAN", "PRIYA", "MAYA", "DEV", "CHRIS", "NORA", "OMAR", "LEO"]
P2P_LAST = ["PATEL", "KIM", "GARCIA", "SMITH", "NGUYEN", "SHAH", "LEE", "BROWN", "CHEN", "ROSSI"]


def _digits(rng, n):
    return "".join(rng.choice("0123456789") for _ in range(n))


def _store_number(rng):
    return rng.choice([
        f"#{rng.randint(100, 99999)}", f"{_digits(rng, 4)}",
        f"STORE {rng.randint(10, 9999)}", f"NO {rng.randint(10, 9999)}",
    ])


def _ref(rng):
    return rng.choice([_digits(rng, rng.randint(6, 10)), f"XXXX{_digits(rng, 4)}"])


def _chars_for_alnum(text, n):
    """Length of the shortest prefix of text holding n letters/digits (or all of it)."""
    count = 0
    for i, ch in enumerate(text):
        if ch.isalnum():
            count += 1
            if count == n:
                return i + 1
    return len(text)


def _finish(s, rng):
    s = " ".join(s.split())
    if rng.random() < 0.15:
        s = s.title()
    return s


def render_merchant(m, rng):
    base = rng.choice(m.forms)
    p_prefix = 0.05 if m.online else (0.65 if m.kind == "local" else 0.15)
    prefix = rng.choice(PROCESSOR_PREFIXES) if rng.random() < p_prefix else ""
    wallet = rng.choice(WALLET_PREFIXES) if rng.random() < 0.06 else ""
    head = wallet + prefix
    tail = []
    if not m.online and rng.random() < 0.5:
        tail.append(_store_number(rng))
    if not m.online and rng.random() < 0.55:
        city, st = rng.choice(CITIES)
        tail.append(f"{city} {st}")
    elif m.online and rng.random() < 0.2:
        tail.append(rng.choice(["CA", "WA", "NY", "800-555-" + _digits(rng, 4)]))
    if rng.random() < 0.12:
        tail.append(_ref(rng))
    s = head + base + (" " + " ".join(tail) if tail else "")
    if rng.random() < 0.3:
        # truncate like a card network field, but never cut into the merchant name
        keep = len(head) + _chars_for_alnum(base, 8)
        s = s[: max(keep, rng.randint(18, 32))].rstrip()
    return _finish(s, rng)


def render_p2p(m, rng):
    first, last = rng.choice(P2P_FIRST), rng.choice(P2P_LAST)
    if m.canonical == "Venmo":
        s = rng.choice([f"VENMO PAYMENT {_digits(rng, 10)}", f"VENMO *{first} {last[0]}",
                        f"VENMO CASHOUT {_digits(rng, 8)}"])
    elif m.canonical == "Zelle":
        s = rng.choice([f"ZELLE TO {first} {last}", f"ZELLE FROM {first} {last}",
                        f"ZELLE PAYMENT TO {first} {last[0]} CONF# {_digits(rng, 7)}"])
    elif m.canonical == "Cash App":
        s = rng.choice([f"CASH APP*{first} {last}", f"CASH APP*{first}",
                        f"CASH APP*{first} {last} {_digits(rng, 4)}"])
    else:
        s = rng.choice([f"APPLE CASH SENT MONEY {_digits(rng, 4)}",
                        f"APPLE CASH {first} {last[0]} {_digits(rng, 6)}"])
    return _finish(s, rng)


def render_no_signal(rng):
    mm, dd = f"{rng.randint(1, 12):02d}", f"{rng.randint(1, 28):02d}"
    s = rng.choice([
        "PAYMENT THANK YOU", "ONLINE PAYMENT - THANK YOU", "AUTOPAY PAYMENT-THANK YOU",
        f"POS {_digits(rng, 8)}", f"POS DEBIT {_digits(rng, 8)} {_digits(rng, 4)}",
        "SEPA CREDIT TRANSFER", f"SEPA DIRECT DEBIT {_digits(rng, 8)}",
        f"DIRECT DEBIT MANDATE REF {_digits(rng, 10)}", f"ACH WEB {_digits(rng, 7)}",
        f"CHECKCARD {_digits(rng, 4)}", f"PURCHASE AUTHORIZED ON {mm}/{dd} {_digits(rng, 10)}",
        f"DEBIT CARD PURCHASE {_digits(rng, 6)}", f"CCD DEBIT {_digits(rng, 8)}",
    ])
    if s.endswith("YOU") and rng.random() < 0.6:
        s += " " + _digits(rng, rng.randint(3, 6))
    return _finish(s, rng)


# --- splits (hash based, so they need no global state and work inside Spark) ---
def _hash01(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16) / 2 ** 32


def is_unseen_merchant(m, seed):
    """Held-out merchants appear only in test_unseen. Only real merchants qualify."""
    if m.kind not in ("chain", "local"):
        return False
    return _hash01(seed, "unseen", m.canonical) < UNSEEN_FRACTION


def split_for(m, raw, seed):
    if is_unseen_merchant(m, seed):
        return "test_unseen"
    h = _hash01(seed, "row", raw)
    return "train" if h < 0.8 else ("val" if h < 0.9 else "test_seen")


def generate_for_merchant(m, seed=0, scale=1.0, split_seed=None):
    """All rows for one merchant. Deterministic in (seed, merchant).

    `seed` decides which strings are generated. `split_seed` decides which
    merchants are held out and which split a row lands in; it defaults to
    `seed`. To make MORE training data without touching the test sets, vary
    `seed` and keep `split_seed` fixed (the Spark job does this)."""
    split_seed = seed if split_seed is None else split_seed
    rng = random.Random(f"{seed}|{m.canonical}")
    n = max(1, int(round(rng.randint(*m.rows) * scale)))
    rows = []
    for _ in range(n):
        if m.kind == "no_signal":
            raw = render_no_signal(rng)
        elif m.kind == "p2p":
            raw = render_p2p(m, rng)
        else:
            raw = render_merchant(m, rng)
        rows.append({
            "raw": raw, "merchant": m.canonical, "category": m.category,
            "kind": m.kind, "split": split_for(m, raw, split_seed),
        })
    return rows


def generate_all(seed=0, scale=1.0):
    """Every row, deduplicated by raw string. A raw string that would carry two
    different labels is dropped entirely (ambiguous, so unfair to score)."""
    seen, conflicts = {}, set()
    for m in ALL_MERCHANTS:
        for r in generate_for_merchant(m, seed, scale):
            prev = seen.get(r["raw"])
            if prev is None:
                seen[r["raw"]] = r
            elif (prev["merchant"], prev["category"]) != (r["merchant"], r["category"]):
                conflicts.add(r["raw"])
    return [r for raw, r in seen.items() if raw not in conflicts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--out", default="data/transactions")
    ap.add_argument("--sample", type=int, default=0, help="print N random rows")
    a = ap.parse_args()

    rows = generate_all(a.seed, a.scale)
    os.makedirs(a.out, exist_ok=True)
    by_split = {}
    for r in rows:
        by_split.setdefault(r["split"], []).append(r)
    for name, rs in by_split.items():
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")

    print(f"{len(rows)} rows, {len(ALL_MERCHANTS)} merchants (incl. p2p + no-signal)")
    print("splits:", dict(Counter(r["split"] for r in rows)))
    print("kinds: ", dict(Counter(r["kind"] for r in rows)))
    print("categories:", dict(Counter(r["category"] for r in rows)))
    if a.sample:
        rng = random.Random(a.seed)
        for r in rng.sample(rows, min(a.sample, len(rows))):
            print(f'{r["raw"]!r:52} -> {r["merchant"]} / {r["category"]}  [{r["split"]}]')


if __name__ == "__main__":
    main()
