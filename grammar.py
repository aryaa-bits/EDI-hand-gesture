"""ISL word order <-> English sentences.

ISL usually puts time words first, drops "am/is/are/the/to", puts the verb
near the end and question words last:  I SCHOOL GO  /  YOU NAME WHAT.
These rules cover common everyday sentences. Add words to the tables as
you add signs.
"""

TIME = {"YESTERDAY": "past", "TOMORROW": "future", "TODAY": "present", "NOW": "present"}
QUESTION = ["WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW"]
# subject, form of "be", possessive, form of "do"
PRONOUN = {"I": ("I", "am", "my", "do"), "YOU": ("you", "are", "your", "do"),
           "HE": ("he", "is", "his", "does"), "SHE": ("she", "is", "her", "does"),
           "WE": ("we", "are", "our", "do"), "THEY": ("they", "are", "their", "do")}
# base, he/she form, past, -ing form (None = not used with -ing, e.g. "want")
VERB = {"GO": ("go", "goes", "went", "going"), "COME": ("come", "comes", "came", "coming"),
        "EAT": ("eat", "eats", "ate", "eating"), "DRINK": ("drink", "drinks", "drank", "drinking"),
        "READ": ("read", "reads", "read", "reading"), "PLAY": ("play", "plays", "played", "playing"),
        "HELP": ("help", "helps", "helped", "helping"), "WANT": ("want", "wants", "wanted", None),
        "LIKE": ("like", "likes", "liked", None), "NEED": ("need", "needs", "needed", None)}
PLACE = {"SCHOOL": "to school", "HOME": "home", "MARKET": "to the market",
         "HOSPITAL": "to the hospital", "OFFICE": "to the office"}
COUNTABLE = {"BOOK": "a book", "PEN": "a pen", "BALL": "a ball", "APPLE": "an apple"}
GREETING = {"HELLO": "Hello", "THANK YOU": "Thank you", "THANK": "Thank you"}


def _cap(s):
    return s[:1].upper() + s[1:]


def to_english(tokens):
    """tokens: signs in the order they were signed, e.g. ["I", "GO", "SCHOOL"]."""
    t = [str(x).upper() for x in tokens if str(x).strip()]
    if not t:
        return ""
    greetings = [GREETING[x] for x in t if x in GREETING]
    t = [x for x in t if x not in GREETING]
    if not t:
        return ". ".join(greetings) + "."
    prefix = (", ".join(greetings) + ". ") if greetings else ""

    time_word = next((x for x in t if x in TIME), None)
    tense = TIME[time_word] if time_word else "present"
    q = next((x for x in t if x in QUESTION), None)
    subj = next((x for x in t if x in PRONOUN), None)
    verb = next((x for x in t if x in VERB), None)
    rest = [x for x in t if x not in (time_word, q, subj, verb)]

    if q:
        Q = _cap(q.lower())
        if "NAME" in rest:
            return prefix + f"{Q} is {PRONOUN[subj][2] if subj else 'your'} name?"
        if verb:
            s = PRONOUN[subj or "YOU"]
            v = VERB[verb]
            if tense == "past":
                return prefix + f"{Q} did {s[0]} {v[0]}?"
            if tense == "future":
                return prefix + f"{Q} will {s[0]} {v[0]}?"
            if v[3]:
                return prefix + f"{Q} {s[1]} {s[0]} {v[3]}?"
            return prefix + f"{Q} {s[3]} {s[0]} {v[0]}?"
        if rest:
            return prefix + f"{Q} is the {rest[0].lower()}?"
        return prefix + f"{Q}?"

    if "NAME" in rest:                     # I NAME R-U-S-H-I  ->  My name is Rushi.
        owner = PRONOUN[subj][2] if subj else "my"
        names = " ".join(_cap(n.lower()) for n in rest if n != "NAME")
        return prefix + (f"{_cap(owner)} name is {names}." if names else f"{_cap(owner)} name.")

    pron = dict(PRONOUN)
    s_key = subj
    if not s_key and verb and rest and t.index(rest[0]) < t.index(verb):
        noun = rest.pop(0)                 # MOTHER GO MARKET -> "Mother is going to the market."
        pron[noun] = (noun.lower(), "is", noun.lower() + "'s", "does")
        s_key = noun
    elif not s_key and verb:
        s_key = "I"
    PRONOUN_ = pron
    parts = []
    if time_word and time_word != "NOW":
        parts.append(time_word.lower())
    if s_key:
        parts.append(PRONOUN_[s_key][0])
    if verb:
        v = VERB[verb]
        if tense == "past":
            parts.append(v[2])
        elif tense == "future":
            parts.append("will " + v[0])
        elif v[3]:
            parts.append(f"{PRONOUN_[s_key][1]} {v[3]}")
        else:
            parts.append(v[1] if s_key not in ("I", "YOU", "WE", "THEY") else v[0])
        for n in rest:
            if verb in ("GO", "COME") and n in PLACE:
                parts.append(PLACE[n])
            else:
                parts.append(COUNTABLE.get(n, n.lower()))
    elif rest:
        if s_key:
            be = PRONOUN_[s_key][1]
            if tense == "past":
                be = "were" if s_key in ("YOU", "WE", "THEY") else "was"
            parts.append(be)
        parts.append(" ".join(COUNTABLE.get(n, n.lower()) for n in rest))
    if time_word == "NOW":
        parts.append("now")
    sentence = " ".join(parts).strip()
    return prefix + _cap(sentence) + "."


DROP = {"am", "is", "are", "was", "were", "a", "an", "the", "to", "will", "do", "does", "did", "be"}
LEMMA = {"going": "go", "went": "go", "goes": "go", "gone": "go", "coming": "come", "came": "come",
         "comes": "come", "eating": "eat", "ate": "eat", "eats": "eat", "drinking": "drink",
         "drank": "drink", "wants": "want", "wanted": "want", "likes": "like", "liked": "like",
         "playing": "play", "played": "play", "reading": "read", "helping": "help",
         "needs": "need", "needed": "need", "thanks": "thank you"}


def to_isl_order(text):
    """English text -> list of ISL signs in ISL order."""
    words = "".join(c if c.isalnum() or c.isspace() else " " for c in str(text).lower()).split()
    joined, i = [], 0
    while i < len(words):  # keep "thank you" together
        if words[i] == "thank" and i + 1 < len(words) and words[i + 1] == "you":
            joined.append("thank you"); i += 2
        else:
            joined.append(words[i]); i += 1
    ws = [LEMMA.get(w, w) for w in joined if w not in DROP]
    times = [w for w in ws if w.upper() in TIME]
    qs = [w for w in ws if w.upper() in QUESTION]
    verbs = [w for w in ws if w.upper() in VERB]
    others = [w for w in ws if w not in times and w not in qs and w not in verbs]
    return [w.upper() for w in times + others + verbs + qs]
