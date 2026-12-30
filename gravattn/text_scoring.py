"""Phrase lists and number extraction for scoring generated explanations.

Each entry holds an English and a Chinese regular expression. The lists describe the outputs of
this study and have not been validated against human ratings.
"""

import re

from gravattn.rules import FOOT_LIMIT, KNEE_LIMIT

NEVER = r"$^"

_TOO_STRAIGHT = (
    r"over-?extended|overly extended|hyper-?extended|too straight"
    r"|(not|in) ?sufficiently bent|lacks the necessary bend",
    r"过度伸直|过伸|太直|弯曲(角度|程度)?不[足够]",
)

# Statements with the wrong direction. They are ignored inside advice ("should be above ...").
OPPOSITE = {
    "23a": (r"too high|above (the )?horizontal", r"过高|太高|高于水平"),
    "23b": _TOO_STRAIGHT,
    "26": (r"too high|knee is above (the )?waist", r"过高|太高|膝部?已?高于腰"),
    "50a_high": (r"below (the )?horizontal|too low", r"低于水平|过低|太低"),
    "50a_low": (r"too high|above 45", r"过高|太高|高于(水平)?45"),
    "50b": _TOO_STRAIGHT,
    "50c": (NEVER, NEVER),
}

_BEND_MORE = (
    r"bend(ing)? the (rear |raised )?(leg|knee) more|should be obviously bent"
    r"|increase the bend|flexed more",
    r"应(该)?弯曲|(加大|增加)(膝(关节|部)?)?弯曲",
)

# Corrections that would increase the deviation
WRONG_ADVICE = {
    "23a": (r"lower (the |your )(raised )?leg", r"降低(抬腿|上举腿)"),
    "23b": _BEND_MORE,
    "26": (r"lower (the |your )(raised )?knee", r"降低膝"),
    "50a_high": (
        r"raise (the |your )(front )?thigh",
        r"[应需请][^，。；|]{0,6}抬高(前腿)?大腿",
    ),
    "50a_low": (r"lower (the |your )(front )?thigh|sink (lower|deeper)", r"降低(前腿)?大腿"),
    "50b": _BEND_MORE,
    "50c": (r"lift (the |your )(rear )?(foot|heel) more", r"抬高后脚跟"),
}

# Terms that belong to the criterion of another rule
OTHER_CRITERION = {
    "23a": (r"waist|crouch", r"腰|仆步|虚步"),
    "23b": (r"waist|crouch|horizontal", r"腰|仆步|虚步|水平"),
    "26": (r"horizontal|crouch", r"(?<!腰部)水平|仆步|虚步|未伸直"),
    "50a": (r"waist|crouch", r"腰|仆步|虚步"),
    "50b": (r"waist|crouch|horizontal", r"腰|仆步|虚步|水平"),
    "50c": (r"waist|crouch|horizontal", r"腰|仆步|虚步|水平"),
}

# Comparisons of the value with the limit that have the wrong sign, for values that are too low
# and too high, respectively
WRONG_COMPARISON = {
    "low": (
        r"\babove (the )?(allowed |permitted |lower )?(limit|range)",
        r"(超过|高于|大于)了?(允许)?的?(界限|限值|范围|\d)",
    ),
    "high": (
        r"\bbelow (the )?(allowed |permitted |upper )?(limit|range)",
        r"(低于|小于)了?(允许)?的?(界限|限值|范围|\d)",
    ),
}

ADVICE = (
    r"(\b(should|must|needs?|keep|ensur\w*|so that|until|raise|straighten|requirement|avoid"
    r"|correct the \w+( \w+)? to be)\b|应|需|要|保持|确保|使|直到|直至|避免)[^.;，。；|]*$"
)

UNITS = r"°|º|degrees?|度|%|％|percent|mm|毫米|cm|厘米"
VALUE = re.compile(rf"(?<![\d.])([-−–]?\d+(?:\.\d+)?)\s*(?:{UNITS})")
RANGE_START = re.compile(
    r"(?<![\d.])([-−]?\d+(?:\.\d+)?)\s*(?:to|-|–|至|到|~)\s*[-−]?\d+(?:\.\d+)?\s*(?:°|degrees?|度|%)"
)
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
ONES = "one two three four five six seven eight nine".split()
ENGLISH_NUMERAL = re.compile(
    rf"\b(ten|fifteen|hundred|{'|'.join(TENS)})(?:[- ]({'|'.join(ONES)}))?\b(?= degrees?| percent)",
    re.IGNORECASE,
)
CHINESE_NUMERAL = re.compile(r"[一二三四五六七八九十百]+(?=度|毫米|厘米|％)")
WORD_VALUE = {
    "ten": 10,
    "fifteen": 15,
    "hundred": 100,
    **{w: 10 * k for k, w in enumerate(TENS, 2)},
    **{w: k for k, w in enumerate(ONES, 1)},
}


def chinese_value(text):
    """Value of a Chinese numeral below 1000."""
    total = digit = 0
    for c in text:
        if c in "十百":
            total += max(digit, 1) * (10 if c == "十" else 100)
            digit = 0
        else:
            digit = "零一二三四五六七八九".index(c)
    return total + digit


def stated_numbers(line, code):
    """All numbers with a unit in a line, without the rule code."""
    text = re.sub(r"(?<!\d)" + re.escape(code) + r"(?!\d)", " ", line, count=1)
    values = [float(re.sub("[−–]", "-", m[1])) for m in VALUE.finditer(text)]
    values += [float(m[1].replace("−", "-")) for m in RANGE_START.finditer(text)]
    for m in ENGLISH_NUMERAL.finditer(text):
        values.append(WORD_VALUE[m[1].lower()] + (WORD_VALUE[m[2].lower()] if m[2] else 0))
    values += [chinese_value(m[0]) for m in CHINESE_NUMERAL.finditer(text)]
    return values


def supported_numbers(d):
    """Numbers that a line may state: measurement, limits of the code, interval and time."""
    limits = {
        "23a": [0],
        "23b": [KNEE_LIMIT, 180],
        "26": [0],
        "50a": [0, 45],
        "50b": [KNEE_LIMIT, 180],
        "50c": [0, FOOT_LIMIT],
    }[d["code"]]
    interval = [d["half_width"], 80] if d["half_width"] else []
    return [d["value"], abs(d["value"]), *limits, 100 * d["time"], *interval]


def wrong_direction(line, d, lang):
    """True if the line states or corrects the deviation in the wrong direction."""
    j = 0 if lang == "en" else 1
    key = d["code"]
    if key == "50a":
        key = "50a_low" if d["value"] < 0 else "50a_high"
    if re.search(WRONG_ADVICE[key][j], line, re.IGNORECASE):
        return True
    side = "high" if key in ("50a_high", "50c") else "low"
    for pattern in (OPPOSITE[key][j], WRONG_COMPARISON[side][j]):
        for m in re.finditer(pattern, line, re.IGNORECASE):
            if not re.search(ADVICE, line[: m.start()], re.IGNORECASE):
                return True
    return False


def wrong_criterion(line, d, lang):
    """True if the line refers to the criterion of another rule."""
    pattern = OTHER_CRITERION[d["code"]][0 if lang == "en" else 1]
    return bool(re.search(pattern, line, re.IGNORECASE))
