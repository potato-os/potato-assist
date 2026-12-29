"""Spoken delays ("in an hour and twenty minutes") for Home Assistant's schedule_command tool.

Small models turn plain delays into the right tool arguments, but not fractions and mixed ones: "half an hour" became
hours 0, and Home Assistant runs a command with a delay of 0 at once. So plain_times() rewrites those delays before the
model reads them, and check_delay() compares the finished tool call with the delay the user asked for. English only: in
other languages nothing is rewritten, and only a missing or zero delay is caught.
"""

import re

UNITS = {"second": 1, "seconds": 1, "sec": 1, "secs": 1, "minute": 60, "minutes": 60, "min": 60, "mins": 60,
         "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600}
SMALL = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
SYMBOLS = {"½": 0.5, "¼": 0.25, "¾": 0.75}
TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[½¼¾]|[a-z]+|[^\sa-z0-9]", re.I)
BEFORE = {"in", "after", "wait"}  # a delay starts with one of these, or ends with "from now"
ABOUT = {"about", "around", "roughly", "approximately", "exactly", "just", "another"}
QUESTION = re.compile(r"\W*(how|what|when|which|why|who|where)\b", re.I)  # "How many minutes are in half an hour?"
VAGUE = re.compile(r"\blater\b|\bsoon\b|\bsome ?time\b|\beventually\b|\b(in|after) a (little |short )?(while|bit|moment)\b", re.I)
# Any other sign of a time: a unit, a clock time, a part of the day, a weekday.
TIME = re.compile(r"\b(sec|second|min|minute|hr|hour|day|week|month)s?\b|\bat (about |around )?(a |half |quarter )?(\d|one|two|three|four|"
                  r"five|six|seven|eight|nine|ten|eleven|twelve|quarter)|\d[:.]\d\d|\d ?[ap]\.?m\b|o'?clock|\b(noon|midday|midnight|"
                  r"morning|afternoon|evening|tonight|night|tomorrow|sunrise|sunset|dawn|dusk|(mon|tues|wednes|thurs|fri|satur|sun)day)\b", re.I)
# A point in time, which a delayed command cannot wait for. Not "at 50 percent" or "for the evening".
CLOCK = re.compile(r"\bat (about |around |exactly )?((a )?quarter (past|to) |half past |half )?(\d{1,2}([:.]\d\d)?|one|two|three|four|five|six|"
                   r"seven|eight|nine|ten|eleven|twelve)\b(?!\s*(%|°|\d|percent|per cent|degrees|watts?|hundred|and\b))|"
                   r"\bat (noon|midday|midnight|sunrise|sunset|dawn|dusk)\b|\btomorrow\b|"
                   r"\bon (mon|tues|wednes|thurs|fri|satur|sun)day\b", re.I)
# The words around a delay that go with it when it is cut out of a request.
HEAD = re.compile(r"(\b(in|after|wait)\s+)?(\b(about|around|roughly|approximately|exactly|just|another)\s+)*$", re.I)
CLOCK_TAIL = r"(\s*([ap]\.?m\b\.?|o'?clock|(in the |at )?(morning|afternoon|evening|night|noon)))*"
ENGLISH = re.compile(r"\b(the|my|it|turn|switch|set|put|make|open|close|lock|unlock|start|stop|lights?)\b", re.I)


class _Reader:
    """Reads numbers and durations from a text. Every method takes a token index and returns (value, next index) or None."""

    def __init__(self, text):
        self.spans = [(m.group().lower(), m.start(), m.end()) for m in TOKEN.finditer(text)]

    def at(self, i):
        return self.spans[i][0] if 0 <= i < len(self.spans) else ""

    def skip(self, i, *words):
        return i + 1 if self.at(i) in words else i

    def below_hundred(self, i):
        w = self.at(i)
        if w in TENS:
            j = self.skip(i + 1, "-")
            one = SMALL.get(self.at(j), 0)
            return (TENS[w] + one, j + 1) if 0 < one < 10 else (TENS[w], i + 1)
        return (SMALL[w], i + 1) if w in SMALL else None

    def number(self, i):
        w = self.at(i)
        if w[:1].isdigit():
            value, i = float(w.replace(",", ".")), i + 1
            if self.at(i) in SYMBOLS:
                return value + SYMBOLS[self.at(i)], i + 1
            if self.at(i + 1) == "/" and self.at(i) in ("1", "3") and self.at(i + 2) in ("2", "4"):  # 1 1/2
                return value + int(self.at(i)) / int(self.at(i + 2)), i + 3
            if self.at(i) == "/" and self.at(i + 1) in ("2", "4"):  # 1/2
                return value / int(self.at(i + 1)), i + 2
            return value, i
        if w in SYMBOLS:
            return SYMBOLS[w], i + 1
        if w in ("a", "an"):
            if self.at(i + 1) == "couple":
                return 2, self.skip(i + 2, "of")
            got = (1, i + 1)
        else:
            got = self.below_hundred(i)
        if got and self.at(got[1]) == "hundred":
            rest = self.below_hundred(self.skip(got[1] + 1, "and"))
            return (100 * got[0] + rest[0], rest[1]) if rest else (100 * got[0], got[1] + 1)
        return got

    def fraction(self, i):
        """half, a half, a quarter, three quarters"""
        j = self.skip(i, "a", "one")
        if self.at(j) in ("half", "quarter"):
            return {"half": 0.5, "quarter": 0.25}[self.at(j)], j + 1
        if self.at(i) in ("three", "3"):
            j = self.skip(i + 1, "-")
            if self.at(j) == "quarters":
                return 0.75, j + 1
        return None

    def part(self, i):
        """One amount with its unit -> (seconds, next index, seconds in the unit, plain)."""
        got = self.fraction(i)
        if got:
            j = self.skip(self.skip(self.skip(got[1], "-"), "of"), "a", "an")
            if self.at(j) in UNITS:
                unit = UNITS[self.at(j)]
                return got[0] * unit, j + 1, unit, False
        got = self.number(i)
        if not got:
            return None
        value, j = got
        plain = value == int(value)
        if self.at(j) == "and":  # two and a half hours
            more = self.fraction(j + 1)
            if more and self.at(more[1]) in UNITS:
                value, j, plain = value + more[0], more[1], False
        j = self.skip(j, "-")
        if self.at(j) not in UNITS:
            return None
        unit = UNITS[self.at(j)]
        seconds, j = value * unit, j + 1
        if self.at(j) == "and":  # an hour and a half
            more = self.fraction(j + 1)
            if more and self.at(more[1]) not in UNITS and self.at(more[1]) not in ("of", "a", "an", "-"):
                seconds, j, plain = seconds + more[0] * unit, more[1], False
        return seconds, j, unit, plain

    def duration(self, i):
        """An hour, twenty minutes and ten seconds -> (seconds, next index, plain). Plain: one whole number, one unit."""
        got = self.part(i)
        if not got:
            return None
        seconds, i, unit, plain = got
        while True:
            more = self.part(self.skip(self.skip(i, ","), "and"))
            if not more or more[2] >= unit:
                last = self.below_hundred(i) or ((int(self.at(i)), i + 1) if self.at(i).isdigit() else None)
                if unit > 1 and last and 0 < last[0] < 60 and self.at(last[1]) in ("", ".", ",", "!", "?", "please", "timer"):
                    return seconds + last[0] * unit / 60, last[1], False  # one minute thirty
                return seconds, i, plain
            seconds, i, unit, plain = seconds + more[0], more[1], more[2], False


def delays(text):
    """Every delay in the text as (start, end, seconds, plain); start and end are positions in the text."""
    r, out, i = _Reader(text), [], 0
    while i < len(r.spans):
        got = r.duration(i)
        if not got:
            i += 1
            continue
        seconds, end, plain = got
        before = i - 1
        while r.at(before) in ABOUT:
            before -= 1
        stop = r.spans[end - 1][2]
        alone = before < 0 and all(w in ("please", ",", ".", "!") for w, _, _ in r.spans[end:])  # the answer to "When?"
        if alone or r.at(before) in BEFORE or (r.at(end), r.at(end + 1)) == ("from", "now"):
            tail = re.match(r"['’]s?\s+time\b", text[stop:], re.I)  # in half an hour's time
            if seconds >= 1:
                out.append((r.spans[i][1], stop + (tail.end() if tail else 0), round(seconds), plain))
        i = end
    return out


def durations(text):
    """Every length of time in the text, however it is said ("a ten minute timer"), as (start, end, seconds, sure). Not sure:
    a number stands next to it, as in "five to ten minutes"."""
    r, out, i = _Reader(text), [], 0
    while i < len(r.spans):
        got = r.duration(i)
        if not got:
            i += 1
            continue
        seconds, end, _ = got
        number = [w[:1].isdigit() or w in SMALL or w in TENS for w in (r.at(end), r.at(i - 1), r.at(i - 2))]
        sure = not (number[0] or number[1] or number[2] and r.at(i - 1) in ("to", "or", "-", "–"))
        if seconds >= 1:
            out.append((r.spans[i][1], r.spans[end - 1][2], round(seconds), sure))
        i = end
    return out


def has_number(text):
    return any(w[:1].isdigit() or w in SMALL or w in TENS for w, _, _ in _Reader(text).spans)


def without_times(text):
    """The request without its time: "In ten minutes, turn off the fan" and "Turn off the fan at seven" -> "turn off the fan"."""
    for start, end, _, _ in reversed(durations(text)):
        tail = re.sub(r"^(['’]s?\s+time\b|\s+from now\b)", "", text[end:], flags=re.I)
        text = HEAD.sub("", text[:start]) + " " + tail
    text = VAGUE.sub(" ", re.sub(rf"(?:{CLOCK.pattern}){CLOCK_TAIL}", " ", text, flags=re.I))
    text = re.sub(r"\s+([,.;!?])", r"\1", re.sub(r"\s+", " ", text))
    return re.sub(r"^(\W+|(and|then|please)\b)+|[\s,;]+$", "", text, flags=re.I)


def total(args):
    try:
        return sum(int(args.get(key) or 0) * unit for key, unit in (("hours", 3600), ("minutes", 60), ("seconds", 1)))
    except (TypeError, ValueError):
        return 0


def with_time(args, seconds):
    """The arguments with this length of time instead of their own."""
    minutes, rest = divmod(seconds, 60)
    return {**{k: v for k, v in args.items() if k not in ("hours", "minutes", "seconds")},
            **{k: v for k, v in (("minutes", minutes), ("seconds", rest)) if v}}


def _plain(seconds):
    minutes, rest = divmod(seconds, 60)
    if not rest:
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    return f"{seconds} seconds" if seconds < 120 else f"{minutes} minutes and {rest} seconds"


def plain_times(text):
    """The text with fractions and mixed delays as plain minutes: "in one and a half hours" -> "in 90 minutes"."""
    if QUESTION.match(text):
        return text
    for start, end, seconds, plain in reversed(delays(text)):
        if not plain:
            text = text[:start] + _plain(seconds) + text[end:]
    return text


def time_missing(request, said):
    """True when nobody gave a time, so a delay in the model's call is made up. said: everything said in the conversation, for
    "yes" after "In 10 minutes?". Only for English, another language may well have named a time."""
    if delays(request) or (TIME.search(request) and not VAGUE.search(request)):
        return False
    if VAGUE.search(request):
        return not TIME.search(VAGUE.sub("", request))
    return bool(ENGLISH.search(request)) and not any(TIME.search(x) for x in said)


def check_delay(args, request):
    """The arguments of a schedule_command call, checked against the user's request -> (args, note for the log).
    If the request has exactly one delay, that delay is used. Without one, a missing or zero delay gives (None, note):
    Home Assistant would run the command at once."""
    given = total(args)
    asked = {seconds for _, _, seconds, _ in delays(request)}
    if len(asked) == 1:
        seconds = asked.pop()
        if given == seconds:
            return args, None
        return with_time(args, seconds), f"delay corrected from {given} to {seconds} seconds"
    if given <= 0:
        return None, f"no delay in {args}, not sent to Home Assistant"
    return args, None

