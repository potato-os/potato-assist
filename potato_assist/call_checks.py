"""Checks a finished tool call against the home and the user's request, before Home Assistant runs it.

Small models copy a whole line of the device list as a name ("Shelf, cosy light"), leave a word out of a name, invent a
time for "later", run "at seven" at once, queue a reminder as if it were a command, or only start a timer when they should
switch something later. What is certain is corrected here, for the rest the user is asked. The questions end with a question
mark: Home Assistant then keeps listening for the answer.
"""

import difflib
import re

import grouped_context
import spoken_times

SCHEDULE_TOOL = "schedule_command"
TIMER_TOOL = "HassStartTimer"
ASK_WHEN = "I need a time for that, for example in 10 minutes. When should I do it?"
NO_CLOCK = "I haven't done that yet: I can't wait for a time of day, only for a length of time, like in 2 hours. How long should I wait?"
NO_REMINDERS = "I can't set reminders here. I can only run a command for one of your devices later."
ASK_LENGTH = "How long should the timer run?"
ASK_AGAIN = "I'm not sure which device you mean. Can you say that again with its name?"
ONE_AT_A_TIME = "I can only do that one at a time. Can you say the first one again?"
NOT_FOR = "I haven't done that yet: I can't switch something for a length of time, only after one, like in 10 minutes."
NO_LATER = "I can't do that later. I can only do it now."
REMIND = re.compile(r"\bremind (me|us)\b|\breminders?\b", re.I)
# What a delayed command can act on. Sensors are left out: one called "One" would make "take one pill" a command.
CONTROLLED = {"automation", "button", "climate", "cover", "fan", "humidifier", "input_boolean", "input_button", "lawn_mower", "light",
              "lock", "media_player", "remote", "scene", "siren", "switch", "vacuum", "valve", "water_heater"}
# A request with one of these wants to be told something: a timer is right, even when it names a device.
TELL = re.compile(r"\b(timers?|countdown|stopwatch|alarms?|remind(ers?)?|wake|alert|notify|beep|ring|buzz|tell (me|us)|let (me|us) know|call (me|us))\b", re.I)
SWITCH = re.compile(r"\b(turn|switch|power|shut)\b.*\b(on|off)\b|\b(lights?|lamps?|fans?|everything)\s+(on|off|out)\b", re.I)
CHANGE = re.compile(r"\b(turn|switch|set|make|put|dim|brighten|open|close|shut|lock|unlock|start|stop|pause|play|run|raise|lower|activate|"
                    r"change)\b", re.I)
KINDS = {"light": "light lights lamp lamps bulb bulbs", "fan": "fan fans", "cover": "blind blinds curtain curtains shutter shutters",
         "switch": "plug plugs socket sockets", "media_player": "tv television speaker music", "lock": "lock locks"}
NO_NAME = {"the", "and", "of", "on", "off", "in", "at", "to", "my", "for", "it", "is"}  # words of names that say nothing
POINTS = re.compile(r"\b(it|them|that one|this one|those|these|there)\b", re.I)


def _listed(messages):
    """The devices in Home Assistant's system prompt, as it lists them. Empty when there is no list."""
    for m in messages:
        text = m.get("content") or ""
        if m.get("role") != "system" or grouped_context.STATIC_HEAD not in text:
            continue
        body = text.split(grouped_context.STATIC_HEAD, 1)[1].split("\n\n", 1)[0]
        return grouped_context._items(body) or []
    return []


def devices(messages):
    """[(names, domain)] from that list; names is the text of the line: the name, then the aliases, joined with ", "."""
    return [(str(i["names"] or "").strip(), i.get("domain")) for i in _listed(messages)]


def check_name(args, known, what="device"):
    """-> (args, note, question). Home Assistant finds a device only by its whole name or one whole alias."""
    name = args.get("name")
    if not isinstance(name, str) or not name.strip() or not known:
        return args, None, None
    wanted, single = name.strip().casefold(), {}
    for names, _ in known:
        for part in names.split(", "):
            single.setdefault(part.strip().casefold(), part.strip())
    if wanted in single or re.fullmatch(r"[a-z_]+\.[a-z0-9_]+", wanted):  # Home Assistant also takes an entity id
        return args, None, None
    for names, _ in known:
        if wanted == names.casefold():  # the line has aliases, else its only name had matched
            first = names.split(", ")[0].strip()
            return {**args, "name": first}, f"name {name!r} shortened to {first!r}", None
    close = difflib.get_close_matches(wanted, [n for n in single if n], 1, 0.6)
    question = f"Did you mean {single[close[0]]}?" if close else "Which one do you mean?"
    return args, f"no {what} is called {name!r}", f"I can't find a {what} called {name.strip()}. {question}"


def at_clock_time(messages):
    """True when the request names a time of day or a day, but no delay. A model that has just read the clock may have worked
    out the delay itself, so then it is trusted."""
    last = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    request = (messages[last].get("content") or "") if last >= 0 else ""
    clock_read = any(c.get("function", {}).get("name", "").endswith("GetDateTime")
                     for m in messages[last + 1:] for c in m.get("tool_calls") or [])
    return bool(spoken_times.CLOCK.search(request)) and not spoken_times.delays(request) and not clock_read


def check_schedule(args, messages, known):
    """-> (args, note, answer). With an answer, args has no time, so Home Assistant refuses it if it is sent after all."""
    said = [m.get("content") or "" for m in messages if m.get("role") in ("user", "assistant")]
    request = next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "user"), "")
    timeless = {k: v for k, v in args.items() if k not in ("hours", "minutes", "seconds")}
    if REMIND.search(request):
        command = str(args.get("command") or "")
        names = [p.strip() for text, domain in known if domain in CONTROLLED for p in text.split(", ") if p.strip()]
        if not any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", command, re.I) for n in names):
            return timeless, f"a reminder, not a command: {command!r}", NO_REMINDERS
    if at_clock_time(messages):
        return None, f"a time of day, the model made up {args}", NO_CLOCK
    fixed, note = spoken_times.check_delay(args, request)
    if fixed is None:
        return timeless, note, ASK_WHEN
    if not spoken_times.delays(request) and spoken_times.time_missing(request, said):
        return timeless, f"the request has no time, the model made up {args}", ASK_WHEN
    return fixed, note, None


def names_device(text, messages):
    """True when the text has a word of a device that can be switched, of its area, or for a kind of device."""
    home = " ".join(f"{i['names']} {i.get('areas') or ''} {KINDS.get(i['domain'], '')}" for i in _listed(messages)
                    if i.get("domain") in CONTROLLED)
    known, words = (set(re.findall(r"[^\W\d_]{2,}", x.casefold())) for x in (home, text))
    return bool(words & known - NO_NAME - set(spoken_times.SMALL))


def check_timer(name, args, messages, tools):
    """A HassStartTimer call -> (tool, args, note, answer). "Turn off the light in ten minutes" becomes a delayed command, and a
    timer gets the length the user said. With an answer, args has no time: Home Assistant refuses a timer without one."""
    said = [(m["role"], m.get("content") or "") for m in messages if m.get("role") in ("user", "assistant") and m.get("content")]
    users = [i for i, (role, _) in enumerate(said) if role == "user"]
    request = said[users[-1]][1] if users else ""
    wanted = request  # what to do; the time is always in the last request
    if len(users) > 1 and users[-1] > 0 and said[users[-1] - 1][1].endswith((ASK_WHEN, NO_CLOCK)):
        wanted = said[users[-2]][1]
    timeless = {k: v for k, v in args.items() if k not in ("hours", "minutes", "seconds")}
    asked = {seconds for _, _, seconds, _ in spoken_times.delays(request)}
    spoken = spoken_times.durations(request)

    if not TELL.search(wanted) and (SWITCH.search(wanted) or CHANGE.search(wanted) and names_device(wanted, messages)):
        note = f"a timer {args} for a command"
        schedule = next((n for t in tools if (n := (t.get("function") or {}).get("name", "")).endswith(SCHEDULE_TOOL)), None)
        if not schedule:
            return name, timeless, note, NO_LATER
        if not asked:
            if spoken_times.CLOCK.search(request):
                return name, timeless, note, NO_CLOCK
            if any(re.search(r"\bfor\s+(\w+\s+)?$", request[:start], re.I) for start, *_ in spoken):
                return name, timeless, note, NOT_FOR
            return name, timeless, note, ASK_WHEN
        if len(asked) > 1:
            return name, timeless, note, ONE_AT_A_TIME
        command = spoken_times.without_times(wanted)
        if POINTS.search(command) or not names_device(command, messages) and not re.search(r"\b(all|everything)\b", command, re.I):
            return name, timeless, note, ASK_AGAIN
        return schedule, spoken_times.with_time({"command": command}, asked.pop()), f"{note}, sent as {command!r} later", None

    lengths = {seconds for _, _, seconds, _ in spoken}
    given = spoken_times.total(args)
    if len(lengths) == 1 and spoken[0][3]:
        seconds = lengths.pop()
        if given == seconds:
            return name, args, None, None
        return name, spoken_times.with_time(args, seconds), f"timer corrected from {given} to {seconds} seconds", None
    if lengths and given > 0:
        return name, args, None, None
    if spoken_times.CLOCK.search(request):
        return name, timeless, f"a time of day, the model made up {args}", NO_CLOCK
    texts = [text for _, text in said]
    if given <= 0 or spoken_times.time_missing(request, texts) and not any(map(spoken_times.has_number, texts)):
        return name, timeless, f"the request has no length, the model made up {args}", ASK_LENGTH
    return name, args, None, None


def check_call(name, args, messages, tools=()):
    """-> (tool, arguments to send, note for the log or None, what to tell the user instead of sending the call or None).
    Arguments None: Home Assistant would run the call, so it must not be sent. tools: what Home Assistant offered."""
    if name.split("__")[-1] == TIMER_TOOL:
        return check_timer(name, args, messages, tools)
    return name, *check_other(name, args, messages)


def check_other(name, args, messages):
    """The same without the tool, which stays."""
    tool = name.split("__")[-1]
    if tool == "GetLiveContext" and args:
        # Small models put device names into the domain, area or name filter and get nothing back. Without filters Home
        # Assistant returns every exposed entity, which is cheap for a few dozen and always contains the answer.
        return {}, f"dropped filters {args}", None
    if tool == SCHEDULE_TOOL:
        return check_schedule(args, messages, devices(messages))
    changes = tool.startswith("Hass") and "Timer" not in tool and "List" not in tool
    if (changes or name.startswith("script__") and not re.search(r"\d", str(args))) and at_clock_time(messages):
        return None, f"a time of day, but the model would do it now: {args}", NO_CLOCK
    if tool.startswith("Hass") and "Timer" not in tool and "name" in args:  # a timer's name is no device
        known = devices(messages)
        if tool.startswith("HassList"):
            return check_name(args, [x for x in known if x[1] == "todo"], "list")
        return check_name(args, known)
    return args, None, None

