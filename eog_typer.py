#!/usr/bin/env python3
"""
eog_typer.py - 4-direction eye-typing MVP (Project IRIS, Neurotech UofT).

The EOG classifier only knows UP / DOWN / LEFT / RIGHT / REST / blink, so this
interface needs nothing else. Until the classifier is ready, the mouse stands in
for where the eyes point and the spacebar for a blink.

    python3 eog_typer.py
    python3 -m unittest -v test_eog_typer.py        (headless)

Words mode (start): four predicted next words, best on RIGHT, then LEFT, DOWN, UP.
Hold the cursor in a box for DWELL_S to pick it, then come back to the centre.
Every ROTATE_S the next four replace them; after SETS_BEFORE_LETTERS unpicked sets
it falls back to letters mode: UP = A-I, LEFT = J-R, DOWN = S-Z, one look per letter
like T9, and RIGHT shows the best matching word. Two spacebar presses = undo.

Next words (and the T9 guesses) come from a small language model (LM_NAME) that
reads the whole sentence so far. Needs `pip install torch transformers`; without
them, or if the model can't load, it falls back to the built-in bigram table.

On macOS use python.org or Homebrew Python (brew install python-tk); Apple's
built-in Python ships an outdated Tk.
"""
from __future__ import annotations

import functools
import heapq
import math
import sys
import time
from typing import Optional

try:
    import tkinter as tk
except ImportError:              # only the window needs Tk; the logic and tests don't
    tk = None

# --------------------------------------------------------------------------- #
# Timings (why: see the design doc, section 8)
# --------------------------------------------------------------------------- #
DWELL_S = 1.0                # ~4x a reading fixation (200-250 ms); practised users: 0.3-0.4
ROTATE_S = 5.0               # read four words and start a dwell
SETS_BEFORE_LETTERS = 3      # 12 unpicked word guesses -> spell instead
TAP_GROUP_MS = 600           # presses closer than this are one blink group
TICK_MS = 50                 # UI update rate

TOP_MATCHES = 6              # letters mode: guesses RIGHT cycles through, and the strip
REST_FRAC = 0.15             # REST circle radius / window width

UP, DOWN, LEFT, RIGHT, REST = "UP", "DOWN", "LEFT", "RIGHT", "REST"
# Rank order of the boxes. Horizontal saccades give the cleanest EOG signal and a
# blink can look like UP, so UP gets the least likely word.
BOXES = (RIGHT, LEFT, DOWN, UP)
GROUPS = {UP: "A–I", LEFT: "J–R", DOWN: "S–Z"}          # letters mode

# --------------------------------------------------------------------------- #
# Word prediction (stand-in for a language model)
# --------------------------------------------------------------------------- #
# Each line: word: likely next words, best first. "<s>" = start of sentence.
BIGRAM_TEXT = """
<s>: I please help yes no you can my what thank
i: want need am feel have love like can
you: are can want need have know see
he: is can wants needs
she: is can wants needs
we: can need want are
they: are can want
it: is hurts was
my: head back leg arm stomach mom dad family
me: please up down now some more
want: to some more water food my the a
need: to help the water a my more some
help: me please now with
please: help come stop call give get turn wait
yes: please I thank more
no: thank I more stop not
water: please now
food: please now
drink: water some please more
eat: now something some more please
bathroom: please now
toilet: please now
pain: in medicine now my
hurt: my here
hurts: my here now
tired: now I and
hot: water drink too
cold: water drink too
hungry: now please and
thirsty: please now
sick: now I please
more: water food please
stop: please it that now
thank: you
thanks: you
go: to home out now
come: here back please now
home: now please
bed: now please
sit: up down please
stand: up please
lie: down please
up: please now
down: please now
now: please I
later: please
mom: please is and
dad: please is and
nurse: please now
doctor: please now
am: tired cold hot hungry thirsty sick okay in
feel: sick tired cold hot good bad better
is: it my good bad here
are: you we they
the: bathroom nurse doctor light door window bed tv
a: drink blanket pillow little nurse doctor
some: water food more help
can: you I we
have: a some pain
like: to the it
love: you
call: my the nurse doctor mom dad
get: me the up some
give: me
turn: on off the over
on: the my
off: the my
light: on off please
tv: on off please
music: on off please
phone: please
read: to me
outside: please now
walk: please now
chair: please
medicine: please now
head: hurts
back: hurts
leg: hurts
arm: hurts
stomach: hurts
chest: hurts
in: my bed pain
with: me you
not: now good okay
what: time is
where: is are
when: is
who: is
how: are
time: is
today: is
tomorrow: please
morning: please
night: please
family: please
friend: please
see: you my the
here: please now
there: please
wait: please
sorry: I
hello: you
bye: you
okay: thank
good: morning night thank
bad: pain
better: thank now
open: the window door
close: the window door
window: please
door: please
blanket: please
pillow: please
too: hot cold
very: tired cold hot hungry thirsty
sleep: now
wash: my
change: my
move: my me
"""

# Common English words, most frequent first (Fry's instant words), with AAC core
# vocabulary moved up near the top.
UNIGRAM_TEXT = """
the of and to a in is you that it he was for on are as with his they I at be this
have from or one had by word but not what all were we when your can said there use
an each which she do how their if will up other about out many then them these so
some her would make like him into time has look two more write go see number no way
could people my than first water been call who its now find long down day did get
come made may part
yes please thank sorry okay hello bye love feel want need help pain hurt hurts tired
hungry thirsty sick bathroom toilet bed nurse doctor mom dad medicine drink juice
coffee tea milk phone music tv blanket pillow chair today tomorrow morning tonight
later wait stay wash better worse fine bad happy sad scared angry bored glad cold hot
over new sound take only little work know place year live me back give most very
after thing our just name good sentence man think say great where help through much
before line right too mean old any same tell boy follow came want show also around
form three small set put end does another well large must big even such because turn
here why ask went men read need land different home us move try kind hand picture
again change off play spell air away animal house point page letter mother answer
found study still learn should world high every near add food between own below
country plant last school father keep tree never start city earth eye light thought
head under story saw left few while along might close something seem next hard open
example begin life always those both paper together got group often run important
until children side feet car mile night walk white sea began grow took river four
carry state once book hear stop without second late miss idea enough eat face watch
far real almost let above girl sometimes mountain cut young talk soon list song being
leave family body color stand sun question fish area mark dog horse birds problem
complete room knew since ever piece told usually friends easy heard order red door
sure become top ship across during short best however low hours black happened whole
measure remember early waves reached listen wind rock space covered fast several hold
himself toward five step passed true hundred against pattern table north slowly money
map farm pulled draw voice seen cried plan notice south sing war ground fall king
town unit figure certain field travel wood fire upon done road half ten fly gave box
finally correct oh quickly person became shown minutes strong stars front fact inches
street decided contain course surface produce building ocean class note nothing rest
carefully inside wheels green known island week less machine base ago stood plane
system behind ran round boat game force brought understand warm common bring explain
dry though language shape deep thousands clear yet government filled heat full check
object am rule among power cannot able six size dark ball material special heavy
pair circle include built matter square perhaps bill felt suddenly test direction
center ready anything divided general energy subject moon region return believe dance
members picked simple cells paint mind cause rain exercise eggs train blue wish drop
developed window difference distance heart sit sum summer wall forest probably legs
sat main winter wide written length reason kept interest arms brother race present
beautiful store job edge past sign record finished discovered wild beside gone sky
glass million west lay weather root meet third months raised represent soft whether
clothes flowers shall teacher held describe drive cross speak solve appear metal son
either ice sleep village result jumped snow ride care floor hill pushed baby buy
century outside everything tall already instead phrase soil copy free hope spring
case laughed nation quite type themselves temperature bright lead everyone method
section lake within dictionary hair age amount scale pounds although per broken
moment tiny possible gold quiet natural lot stone act build middle speed count cat
someone sail rolled bear wonder smiled angle bottom trip hole poor fight surprise
died beat exactly remain dress iron fingers row least catch climbed wrote shouted
continued itself else gas burning design joined foot law ears grass grew skin valley
key brown trouble cool cloud lost sent wear save engine alone drawing east pay single
touch information express mouth yard equal yourself control practice report straight
rise statement stick party seeds suppose woman coast bank period wire choose clean
visit bit whose received garden strange caught fell team captain direct ring serve
child increase history cost maybe business separate break uncle flow lady students
human art feeling supply corner electric tone hit sand provide thus cook bones tail
board modern mine fit addition belong safe guess silent trade rather compare crowd
enjoy except expect flat seven interesting sense string blow famous value wings
movement exciting thick blood lie spot bell fun loud consider suggested thin
position entered fruit tied rich send sight chief eight science major observe
necessary weight meat lifted process hat property particular swim current park sell
shoulder wash block spread wife sharp company radio action yellow truck fair ahead
chance born level column church sister wrong pretty fresh shop especially shoes
actually nose afraid dead sugar office huge similar death score forward experience
rose allow fear workers women bought led difficult match win steel total deal
evening rope cotton apple details entire corn smell tools cows track arrived seat
effect view
"""


def _parse_bigrams(text: str) -> dict:
    table = {}
    for line in text.strip().splitlines():
        key, nxt = line.split(":")
        table[key.strip().lower()] = nxt.split()
    return table


def _dedupe(words) -> list:
    seen, out = set(), []
    for w in words:
        if w.isalpha() and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out


BIGRAMS = _parse_bigrams(BIGRAM_TEXT)
# Every word the typer knows, most frequent first; bigram words not in the list go last.
WORDS = _dedupe(UNIGRAM_TEXT.split() + [w for nxt in BIGRAMS.values() for w in nxt])


def letter_zone(ch: str) -> str:
    """Which box holds this letter in letters mode."""
    ch = ch.lower()
    return UP if ch <= "i" else LEFT if ch <= "r" else DOWN


def _codes(words) -> list:
    return [(w, tuple(letter_zone(c) for c in w)) for w in words]


WORD_CODES = _codes(WORDS)

# --------------------------------------------------------------------------- #
# Language model: scores every next word given the whole sentence
# --------------------------------------------------------------------------- #
LM_NAME = "Qwen/Qwen3-0.6B"      # ~1.2 GB download on first run, then cached
# Steers the model toward short requests to a carer; edit to suit the user.
LM_PROMPT = "A patient who can only move their eyes is talking to their nurse.\nPatient:"
USE_LM = True                    # False -> bigram table only


@functools.cache
def _lm():
    """(torch, tokenizer, model, token ids, words, T9 codes) or None if unavailable.
    Words = vocabulary tokens that are a whole lowercase word (or "I") after a space."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(LM_NAME)
        model = AutoModelForCausalLM.from_pretrained(LM_NAME).eval()
    except Exception as e:                      # no torch, no network, ...
        print(f"language model unavailable ({e}); using the bigram table", file=sys.stderr)
        return None
    ids, words = [], []
    for i in range(len(tok)):
        s = tok.decode([i])
        w = s[1:]
        if s[:1] == " " and w.isascii() and w.isalpha() and (w.islower() or w == "I"):
            ids.append(i)
            words.append(w)
    known = {w.lower() for w in WORDS}
    codes = WORD_CODES + _codes(w for w in words if w.lower() not in known)
    return torch, tok, model, torch.tensor(ids), words, codes


@functools.lru_cache(maxsize=256)
def word_scores(context: tuple) -> dict:
    """Log-probability of each next word after the sentence `context`; {} without the LM.
    ponytail: single-token words only, so a word split into pieces ("don" of "don't")
    can show up; filter against a dictionary if that gets annoying."""
    lm = _lm() if USE_LM else None
    if lm is None:
        return {}
    torch, tok, model, ids, words, _ = lm
    with torch.inference_mode():
        x = tok(LM_PROMPT + "".join(" " + w for w in context), return_tensors="pt").input_ids
        lp = model(x).logits[0, -1].log_softmax(-1)[ids]
    return dict(zip(words, lp.tolist()))


@functools.lru_cache(maxsize=256)
def next_words(context: tuple = ()) -> tuple:
    """Ranked next-word candidates after the sentence `context`: the language model's
    top words (bigram row for the last word without it), then every other known word
    by frequency. Never repeats the last word."""
    scores = word_scores(context)
    prev = context[-1].lower() if context else "<s>"
    best = heapq.nlargest(50, scores, key=scores.get) if scores else BIGRAMS.get(prev, [])
    seen, out = {prev}, []
    for w in best + WORDS:
        if w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return tuple(out)


@functools.lru_cache(maxsize=256)
def t9_matches(keys: tuple, context: tuple = ()) -> tuple:
    """Words whose letters fall in the looked-at groups, in order: exact-length
    matches first, then longer words that start with the sequence, each ranked by the
    language model given `context` (by frequency without it)."""
    n = len(keys)
    scores = word_scores(context)
    lm = _lm() if scores else None
    codes = lm[5] if lm else WORD_CODES
    exact = [w for w, code in codes if code == keys]
    longer = [w for w, code in codes if len(code) > n and code[:n] == keys]
    rank = lambda w: -scores.get(w, float("-inf"))      # stable: ties keep frequency order
    return tuple(sorted(exact, key=rank) + sorted(longer, key=rank))


# --------------------------------------------------------------------------- #
# Input -> zone (the only part the classifier replaces)
# --------------------------------------------------------------------------- #
# Box rectangles as fractions of (width, height): x0, y0, x1, y1.
BOX_RECTS = {UP: (0.27, 0.02, 0.73, 0.20), DOWN: (0.27, 0.80, 0.73, 0.98),
             LEFT: (0.02, 0.30, 0.31, 0.70), RIGHT: (0.69, 0.30, 0.98, 0.70)}


def box_rect(zone: str, w: float, h: float) -> tuple:
    fx0, fy0, fx1, fy1 = BOX_RECTS[zone]
    return fx0 * w, fy0 * h, fx1 * w, fy1 * h


def point_zone(x: float, y: float, w: float, h: float) -> Optional[str]:
    """Cursor position -> zone: a box, REST (inside the centre circle), or None."""
    if math.hypot(x - w / 2, y - h / 2) <= REST_FRAC * w:
        return REST
    for zone in BOXES:
        x0, y0, x1, y1 = box_rect(zone, w, h)
        if x0 <= x <= x1 and y0 <= y <= y1:
            return zone
    return None


class MouseInput:
    """The classifier stand-in. The real one only has to provide
    current_zone(now) -> "UP" | "DOWN" | "LEFT" | "RIGHT" | "REST" | None and call
    Typer.on_blink(now) per blink; nothing else changes."""

    def __init__(self, w: float, h: float):
        self.w, self.h, self.pos = w, h, None

    def move(self, x: float, y: float) -> None:
        self.pos = (x, y)

    def leave(self) -> None:
        self.pos = None

    def current_zone(self, now: float) -> Optional[str]:
        return None if self.pos is None else point_zone(*self.pos, self.w, self.h)


# --------------------------------------------------------------------------- #
# Timers
# --------------------------------------------------------------------------- #
class Dwell:
    """Dwell-to-select with a return-to-centre gate: after a selection nothing can
    be selected until the zone has been REST, so holding still never repeats."""

    def __init__(self, dwell_s: float = DWELL_S):
        self.dwell_s = dwell_s
        self.zone: Optional[str] = None
        self.since = 0.0
        self.armed = True

    def update(self, zone: Optional[str], now: float):
        """Feed the current zone (None = nothing selectable). Returns
        ("select", box, held_s) when a dwell completes, ("cancel", box, held_s)
        when the cursor leaves a box mid-dwell, else None."""
        ev = None
        if zone != self.zone:
            if self.armed and self.zone in BOXES:
                ev = ("cancel", self.zone, now - self.since)
            self.zone, self.since = zone, now
        if zone == REST:
            self.armed = True
        elif self.armed and zone in BOXES and now - self.since >= self.dwell_s:
            self.armed = False
            ev = ("select", zone, now - self.since)
        return ev

    def progress(self, now: float) -> float:
        """0..1 fill of the ring; 0 when nothing is being dwelt on."""
        if not self.armed or self.zone not in BOXES:
            return 0.0
        return min(1.0, (now - self.since) / self.dwell_s)

    def restart(self, now: float) -> None:
        self.since = now


class Rotator:
    """A repeating period timer that can be paused (while a dwell ring fills)."""

    def __init__(self, period: float, now: float = 0.0):
        self.period, self.elapsed, self.t = period, 0.0, now

    def reset(self, now: float) -> None:
        self.elapsed, self.t = 0.0, now

    def update(self, now: float, paused: bool) -> bool:
        """True when the period is up (and restarts it)."""
        if not paused:
            self.elapsed += now - self.t
        self.t = now
        if self.elapsed >= self.period:
            self.elapsed = 0.0
            return True
        return False

    def remaining(self) -> float:
        return max(0.0, 1 - self.elapsed / self.period)


class TapGrouper:
    """Spacebar presses (blinks) less than gap_s apart form one group, reported
    once the group has ended."""

    def __init__(self, gap_s: float = TAP_GROUP_MS / 1000):
        self.gap_s, self.count, self.last = gap_s, 0, 0.0

    def tap(self, now: float) -> Optional[int]:
        """Register a press. Returns the size of a previous group it closed, if any."""
        ended = self.poll(now)
        self.count, self.last = self.count + 1, now
        return ended

    def poll(self, now: float) -> Optional[int]:
        if self.count and now - self.last >= self.gap_s:
            n, self.count = self.count, 0
            return n
        return None


# --------------------------------------------------------------------------- #
# The typer: everything except drawing, driven by an explicit `now`
# --------------------------------------------------------------------------- #
class Typer:
    def __init__(self, now: float = 0.0):
        self.sentence = []
        self.mode = "words"
        self.keys = []               # letters mode: boxes looked at so far, one per letter
        self.set_index = 0           # words mode: which set of four is showing
        self.unpicked = 0            # sets that rotated away with no selection
        self.guess_index = 0         # letters mode: which match RIGHT shows
        self.dwell = Dwell()
        self.rotation = Rotator(ROTATE_S, now)
        self.taps = TapGrouper()
        self.log = []                # (time, message), every action
        self.flash = (float("-inf"), "")   # last blink-group result, for the UI
        self.paused = False          # nothing is selected, rotated or undone while paused

    # ---- what's on screen ----
    def options(self) -> dict:
        """Text in each box."""
        if self.mode == "words":
            i = 4 * self.set_index
            return dict(zip(BOXES, next_words(tuple(self.sentence))[i:i + 4]))
        m = self.matches()
        guess = m[self.guess_index % len(m)] if m else ("no match" if self.keys else "spell…")
        return {**GROUPS, RIGHT: guess}

    def matches(self) -> list:
        """Letters mode: the top words for the key sequence (none before the first key)."""
        if not self.keys:
            return []
        return list(t9_matches(tuple(self.keys), tuple(self.sentence))[:TOP_MATCHES])

    def selectable(self, zone: Optional[str]) -> bool:
        if zone not in BOXES:
            return False
        if self.mode == "letters" and zone == RIGHT:
            return bool(self.matches())
        return zone in self.options()

    # ---- input ----
    def tick(self, now: float, zone: Optional[str]) -> None:
        """Advance to `now` with the eyes on `zone` (from current_zone)."""
        if self.paused:
            self.rotation.update(now, paused=True)      # freeze the countdown
            return
        n = self.taps.poll(now)
        if n:
            self._blink_group(n, now)
        ev = self.dwell.update(zone if zone == REST or self.selectable(zone) else None, now)
        if ev and ev[0] == "select":
            self._select(ev[1], now)
        elif ev:
            self._say(now, f"cancelled {ev[1]} after {ev[2]:.2f} s")
        if self.rotation.update(now, paused=self.dwell.progress(now) > 0):
            self._rotate(now)

    def on_blink(self, now: float) -> None:
        if self.paused:
            return
        n = self.taps.tap(now)
        if n:
            self._blink_group(n, now)

    def toggle_pause(self, now: float) -> None:
        self.paused = not self.paused
        self.dwell.update(None, now)                    # drop a half-filled ring
        self.taps.count = 0                             # and a half-finished blink group
        self._say(now, "paused" if self.paused else "resumed")

    # ---- actions ----
    def _select(self, box: str, now: float) -> None:
        if self.mode == "letters" and box != RIGHT:
            self.keys.append(box)
            self.guess_index = 0
            seq = " ".join(GROUPS[k] for k in self.keys)
            self._say(now, f"letters: + {GROUPS[box]} ({box})   [{seq}]")
        else:
            word = self.options()[box]
            self.sentence.append(word)
            if self.mode == "letters":
                self._say(now, f"selected '{word}' ({box}), back to words mode")
                self.mode, self.keys = "words", []
            else:
                self._say(now, f"selected '{word}' ({box})")
            self._new_context(now)
        self.rotation.reset(now)

    def _rotate(self, now: float) -> None:
        if self.mode == "letters":
            if len(self.matches()) > 1:
                self.guess_index += 1
                self._say(now, f"guess rotated to '{self.options()[RIGHT]}'")
            return
        self.unpicked += 1
        if self.unpicked >= SETS_BEFORE_LETTERS:
            self.mode, self.keys, self.guess_index = "letters", [], 0
            self._say(now, f"{self.unpicked} sets unpicked: letters mode")
        else:
            self.set_index += 1
            self._say(now, f"rotated to set {self.set_index + 1}")

    def _blink_group(self, n: int, now: float) -> None:
        if n != 2:
            msg = "blink ignored" if n == 1 else f"{n} blinks ignored"
        elif self.mode == "letters" and self.keys:
            msg = f"undo: removed {GROUPS[self.keys.pop()]}"
            self.guess_index = 0
        elif self.sentence:
            msg = f"undo: removed '{self.sentence.pop()}'"
            if self.mode == "words":
                self._new_context(now)
        else:
            msg = "undo: nothing to undo"
        if n == 2:
            self.rotation.reset(now)
            self.dwell.restart(now)          # the box text may have changed mid-dwell
        self.flash = (now, msg)
        self._say(now, msg)

    def _new_context(self, now: float) -> None:
        self.set_index = self.unpicked = self.guess_index = 0
        self.rotation.reset(now)

    def _say(self, now: float, msg: str) -> None:
        self.log.append((now, msg))


# --------------------------------------------------------------------------- #
# Window (tkinter)
# --------------------------------------------------------------------------- #
W, H = 900, 640
BG, BOX, LINE, FG, DIM = "#f4f5f7", "#ffffff", "#c9ced6", "#1f2328", "#8b949e"
FILL, ACCENT, REST_BG, DOT = "#1a73e8", "#d9822b", "#eef1f4", "#111111"
BIG, MID = ("Helvetica", 30, "bold"), ("Helvetica", 18)
SMALL, SMALL_BOLD = ("Helvetica", 11), ("Helvetica", 11, "bold")
PAUSE_RECT = (12, H - 50, 122, H - 12)   # bottom-left corner: outside every box and REST


def blend(c1: str, c2: str, a: float) -> str:
    """Mix #rrggbb colours (Tk has no alpha): a=0 -> c1, a=1 -> c2."""
    a = min(1.0, max(0.0, a))
    x, y = int(c1[1:], 16), int(c2[1:], 16)
    return "#" + "".join(f"{round((x >> s & 255) * (1 - a) + (y >> s & 255) * a):02x}"
                         for s in (16, 8, 0))


class App:
    def __init__(self, root):
        self.root = root
        root.title("EOG typer")
        root.configure(bg=BG)
        self.canvas = tk.Canvas(root, width=W, height=H, bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.status = tk.Label(root, anchor="w", bg=BG, fg=FG, font=("Helvetica", 12),
                               padx=10, pady=6)
        self.status.pack(fill="x")
        self.t0 = time.monotonic()
        self.inp = MouseInput(W, H)
        self.typer = Typer(self.t0)
        self.printed = 0
        self.canvas.bind("<Motion>", lambda e: self.inp.move(e.x, e.y))
        self.canvas.bind("<Leave>", lambda e: self.inp.leave())
        root.bind("<space>", lambda e: self.typer.on_blink(time.monotonic()))
        self.canvas.bind("<Button-1>", self.click)
        root.lift()
        root.focus_force()
        self.tick()

    def tick(self):
        now = time.monotonic()
        self.typer.tick(now, self.inp.current_zone(now))
        for t, msg in self.typer.log[self.printed:]:       # full log to the terminal
            print(f"[{t - self.t0:7.2f} s] {msg}", flush=True)
        self.printed = len(self.typer.log)
        self.draw(now)
        self.root.after(TICK_MS, self.tick)

    def click(self, e):
        x0, y0, x1, y1 = PAUSE_RECT
        if x0 <= e.x <= x1 and y0 <= e.y <= y1:
            self.typer.toggle_pause(time.monotonic())

    def draw(self, now):
        c, ty = self.canvas, self.typer
        c.delete("all")
        opts, prog = ty.options(), ty.dwell.progress(now)
        dwelling = ty.dwell.zone if prog > 0 else None

        for box in BOXES:
            x0, y0, x1, y1 = box_rect(box, W, H)
            c.create_rectangle(x0, y0, x1, y1, width=2, outline=FILL if box == dwelling else LINE,
                               fill=blend(BOX, FILL, 0.06 + 0.25 * prog) if box == dwelling else BOX)
            c.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=opts.get(box, ""), font=BIG,
                          width=x1 - x0 - 16, fill=FG if ty.selectable(box) else DIM)
            if box == dwelling:                          # dwell ring, fills clockwise
                rx, ry, r = x1 - 34, y0 + 34, 22
                c.create_oval(rx - r, ry - r, rx + r, ry + r, outline=LINE, width=8)
                c.create_arc(rx - r, ry - r, rx + r, ry + r, start=90, extent=-359.9 * prog,
                             style="arc", outline=FILL, width=8)

        cx, cy, r = W / 2, H / 2, REST_FRAC * W
        armed = ty.dwell.armed
        c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=REST_BG,
                      outline=LINE if armed else ACCENT, width=2 if armed else 4)
        sentence = " ".join(ty.sentence)
        if len(sentence) > 60:
            sentence = "…" + sentence[-59:]
        c.create_text(cx, cy - 0.12 * r, text=sentence or "look at a word for 1 s",
                      width=1.7 * r, font=MID, fill=FG if sentence else DIM)
        if ty.mode == "letters":
            c.create_text(cx, cy + 0.38 * r, font=SMALL_BOLD, fill=ACCENT,
                          text=" · ".join(GROUPS[k] for k in ty.keys) or "spell: one look per letter")
            m = ty.matches()
            c.create_text(cx, cy + r + 24, font=MID, fill=FG,
                          text="   ".join(f"[{w}]" if i == ty.guess_index % len(m) else w
                                          for i, w in enumerate(m)))
        flash_t, flash_msg = ty.flash
        if ty.paused:
            top, col = "PAUSED", ACCENT
        elif ty.taps.count:
            top, col = "blink " + "● " * ty.taps.count, ACCENT
        elif now - flash_t < 1.2:
            top, col = flash_msg, ACCENT
        else:
            top, col = ("" if armed else "back to centre"), ACCENT
        c.create_text(cx, cy - 0.62 * r, text=top, fill=col, font=SMALL_BOLD)

        bw, by = 1.1 * r, cy + 0.66 * r                   # rotation countdown
        c.create_rectangle(cx - bw / 2, by, cx + bw / 2, by + 6, fill=LINE, width=0)
        c.create_rectangle(cx - bw / 2, by, cx - bw / 2 + bw * ty.rotation.remaining(), by + 6,
                           fill=DIM if prog > 0 else FILL, width=0)

        mode = (f"WORDS · set {ty.set_index + 1} of {SETS_BEFORE_LETTERS}" if ty.mode == "words"
                else "LETTERS (T9)")
        c.create_text(12, 10, anchor="nw", text=mode, font=SMALL_BOLD, fill=FG)
        c.create_text(W - 12, 10, anchor="ne", font=SMALL, fill=DIM,
                      text="x2 Space = Double Blink = Undo")

        x0, y0, x1, y1 = PAUSE_RECT                       # play/pause button
        c.create_rectangle(x0, y0, x1, y1, width=2, outline=ACCENT if ty.paused else LINE,
                           fill=blend(BOX, ACCENT, 0.15) if ty.paused else BOX)
        c.create_text((x0 + x1) / 2, (y0 + y1) / 2, font=SMALL_BOLD, fill=FG,
                      text="▶  play" if ty.paused else "❚❚  pause")

        if self.inp.pos:                                  # gaze dot (mouse only)
            x, y = self.inp.pos
            c.create_oval(x - 6, y - 6, x + 6, y + 6, fill=DOT, outline="")

        recent = reversed(ty.log[-3:])
        self.status.config(text="    ·    ".join(f"{t - self.t0:.1f}s {m}" for t, m in recent)
                           or "actions are logged here")


def main() -> int:
    if tk is None:
        sys.exit("tkinter is missing: use python.org Python, or `brew install python-tk` "
                 "for Homebrew's.")
    print(f"loading {LM_NAME}…", flush=True)
    next_words()                     # load + warm up the model before the window opens
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
