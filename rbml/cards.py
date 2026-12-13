"""What the model can know about each card from its definition: one feature
vector per card id, read from alpharune's card source files.

    table, names = card_feature_table(alpharune_dir)     # (CARD_VOCAB + 2, F), F names

Also card_text_table(alpharune_dir): the "text" variant (config.card_embedding
= "text"), a frozen language-model embedding of each card's rules text (by default
the rules text only, TEXT_STYLE = "clean" with TEXT_INCLUDES_STATS = False),
next to the attribute table below (TEXT_WITH_ATTRIBUTES); see the end of this file.

Used by config.card_embedding = "attributes" (model_tokens.CardEmbedding):
instead of a learned row per card id, a card's embedding is computed from
these features, so cards with similar printed attributes start out similar,
including cards the model has never played.

The features (all from the card's .cpp definition):

  type          one-hot: Unit, Spell, Gear, Battlefield, Legend, Rune
  supertype     one-hot: Champion, Signature, Token (none = all zero)
  domain        multi-hot: Body, Calm, Chaos, Fury, Mind, Order
  numbers       energy cost, power cost, might, might bonus, assault, shield,
                deflect values (divided by 10)
  keyword       multi-hot: the engine's keyword set (d.keywords.set(...)):
                Action, Reaction, Hidden, Flow, Assault, Tank, ...
  term          multi-hot: bracketed rules terms in the card text that are
                not keywords: effects like [Stun], [Buff], [Mighty], [Add],
                which the keyword set misses. ([Action] etc. also appear in
                brackets, but they're already keywords.) Kept: words (not the
                one-letter icons like [M], or costs like [2]) used by at least
                MIN_TERM_CARDS cards; a number after the word ([Burn 3]) is
                dropped. Reminder text in (...) is ignored.
  might change  the largest "+N [M]" and "-N [M]" in the text (divided by 10):
                "give a unit +2 might" is the most common effect, written
                with the might icon rather than a bracketed word.
  row kind      two flags: "no card / hidden" (row 0) and "token unit"
                (the last row), which have no definition.

The table is a fixed function of the card files, so every run on the same
alpharune version gets the same table (it's saved with the model, too).
"""
import glob
import os
import re

import numpy as np

from rbml import observation_layout as layout

CARD_TYPES = ["Unit", "Spell", "Gear", "Battlefield", "Legend", "Rune"]
SUPER_TYPES = ["Champion", "Signature", "Token"]
DOMAINS = ["Body", "Calm", "Chaos", "Fury", "Mind", "Order"]
NUMBERS = ["energy_cost", "power_cost", "might", "might_bonus", "assault_value", "shield_value", "deflect_value"]
MIN_TERM_CARDS = 3          # a bracketed term must appear on this many cards to get a feature
NUMBER_SCALE = 10.0


def read_card_files(alpharune_dir):
    """Card id → its parsed definition (dict), from alpharune/src/cards/**/*.cpp."""
    cards = {}
    for path in sorted(glob.glob(os.path.join(alpharune_dir, "src", "cards", "**", "*.cpp"), recursive=True)):
        with open(path) as file:
            source = file.read()
        number = re.search(r"\bd\.id = (\d+);", source)
        if not number:
            continue                                        # helpers, registry, ...
        text = " ".join(re.findall(r'd\.(?:ability|effect)_text = R"RB\((.*?)\)RB"', source, re.S))
        text = re.sub(r"\([^)]*\)", "", " ".join(text.split()))          # drop reminder text
        card_type = re.search(r"d\.card_type = CardType::(\w+);", source)
        super_type = re.search(r"d\.super_type = SuperType::(\w+);", source)
        domains = re.search(r"d\.domains = \{([^}]*)\}", source)
        cards[int(number.group(1))] = {
            "type": card_type.group(1) if card_type else "",
            "super_type": super_type.group(1) if super_type else "",
            "domains": re.findall(r"Domain::(\w+)", domains.group(1)) if domains else [],
            "numbers": {name: int(found.group(1)) for name in NUMBERS
                        if (found := re.search(rf"\bd\.{name} = (-?\d+);", source))},
            "keywords": re.findall(r"d\.keywords\.set\(Keyword::(\w+)\)", source),
            "terms": bracketed_terms(text),
            "might_up": max([int(n) for n in re.findall(r"\+(\d+) \[M\]", text)], default=0),
            "might_down": max([int(n) for n in re.findall(r"-(\d+) \[M\]", text)], default=0),
            "text": text,                                   # rules text (card_text_table)
        }
        cards[int(number.group(1))]["fields"], cards[int(number.group(1))]["unread"] = card_fields(source)
    return cards


def bracketed_terms(text):
    """'[Stun] a unit. [Assault 2]' → {'Stun', 'Assault'}: bracketed words, without
    a trailing number. One-letter icons ([M], [A]) and costs ([2]) are not words."""
    return {match.group(1) for match in re.finditer(r"\[([A-Za-z][A-Za-z\- ]+?)(?:\s+\d+)?\]", text)}


def card_feature_table(alpharune_dir):
    """(CARD_VOCAB + 2, F) float32 table indexed by card id, and the F feature names."""
    cards = read_card_files(alpharune_dir)
    if not cards:
        raise ValueError(f"no card definitions found under {alpharune_dir}/src/cards")
    keywords = sorted({keyword for card in cards.values() for keyword in card["keywords"]})
    term_counts = {}
    for card in cards.values():
        for term in card["terms"]:
            term_counts[term] = term_counts.get(term, 0) + 1
    is_keyword = {keyword.lower() for keyword in keywords}
    terms = sorted(term for term, count in term_counts.items()
                   if count >= MIN_TERM_CARDS and term.replace("-", "").lower() not in is_keyword)

    names = ([f"type:{t}" for t in CARD_TYPES] + [f"supertype:{t}" for t in SUPER_TYPES]
             + [f"domain:{d}" for d in DOMAINS] + NUMBERS
             + [f"keyword:{k}" for k in keywords] + [f"term:{t}" for t in terms]
             + ["might_up", "might_down", "row:none", "row:token"])
    column = {name: i for i, name in enumerate(names)}
    table = np.zeros((layout.CARD_VOCAB + 2, len(names)), dtype=np.float32)
    for card_id, card in cards.items():
        if not 1 <= card_id <= layout.CARD_VOCAB:
            continue                                        # the features use 0 for ids out of range
        row = table[card_id]
        for kind, values in (("type", [card["type"]]), ("supertype", [card["super_type"]]),
                             ("domain", card["domains"]), ("keyword", card["keywords"]),
                             ("term", card["terms"])):
            for value in values:
                if f"{kind}:{value}" in column:
                    row[column[f"{kind}:{value}"]] = 1.0
        for name, value in card["numbers"].items():
            row[column[name]] = value / NUMBER_SCALE
        row[column["might_up"]] = card["might_up"] / NUMBER_SCALE
        row[column["might_down"]] = card["might_down"] / NUMBER_SCALE
    table[0, column["row:none"]] = 1.0                      # no card / hidden
    table[layout.CARD_VOCAB + 1, column["row:token"]] = 1.0  # token unit
    return table, names


# --- card_embedding = "text": an embedding of each card's text ---------------

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # small, free, 384 numbers per text
# What the language model reads for each card:
#   "full"   every field of the card's data in its file (the CardDef block), as
#            written, except the ones in TEXT_LEFT_OUT: id, type, domains, costs,
#            might, keywords and their values, tags, rarity, rules text with its
#            brackets and reminder text, ... One "field: value" line per field, in
#            file order; nothing cleaned up.
#   "clean"  a short sentence: the gameplay stats, then the rules text with icons
#            spelled out and reminder text removed (TEXT_INCLUDES_STATS below).
TEXT_STYLE = "clean"
# TEXT_STYLE = "full": fields that are left out of the text. They name or catalogue
# the card (its name, printing, set, artist, picture) rather than say how it plays.
TEXT_LEFT_OUT = ("def_id", "name", "set_code", "set_name", "public_code",
                 "collector_number", "artist", "image_url")
# The model reads at most this many word pieces per card; card_text_table stops with
# an error if any card is longer, so no card is ever cut off. (512 is the most this
# model's position table allows; sentence-transformers' default is 256.)
MAX_WORD_PIECES = 512
# TEXT_STYLE = "clean" only. True: the text also gives the stats printed outside the
# rules text box: type, domain,
# cost (energy and power), might, gear might bonus and keyword values ("Unit. Domain
# Fury. Cost 3 energy and 1 Fury power. Might 4. Keywords Assault 2. ..."), the same
# numbers card_embedding = "attributes" sees; cards with no rules text still differ.
# False: rules text only (a "purer" test of text, but every card with no text looks
# the same).
TEXT_INCLUDES_STATS = False
# True: card_text_table puts the "attributes" table (card_feature_table: type,
# domains, costs, might, keywords, terms) in front of the text embedding, so the
# "text" variant is the "attributes" variant plus the rules text. False: the text
# embedding alone.
TEXT_WITH_ATTRIBUTES = True
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")


def card_fields(source):
    """Every field of a card file's data block (CardDef d; ... return d;), in file
    order: (fields, unread). fields: name → value as written (a string, or a list
    for {a, b} lists and repeated d.keywords.set(...)); C++ wrappers are removed
    (R"RB(text)RB" → text, CardType::Spell → Spell) but nothing else is changed.
    Developer comments (// ...) are notes, not card data, and are skipped. unread:
    any statement not in a known shape (card_text_table refuses to embed then)."""
    block = re.search(r"CardDef d;(.*?)return d;", source, re.S)
    if not block:
        return {}, []
    strings = []

    def stash(match):                                       # protect raw strings (may hold ; , //)
        strings.append(match.group(1))
        return f"\x00{len(strings) - 1}\x00"

    body = re.sub(r'R"RB\((.*?)\)RB"', stash, block.group(1), flags=re.S)
    body = re.sub(r"//[^\n]*", "", body)
    restore = lambda text: re.sub(r"\x00(\d+)\x00", lambda m: strings[int(m.group(1))], text)
    plain = lambda value: restore(re.sub(r"^\w+::", "", value.strip()))    # Domain::Calm → Calm
    fields, unread = {}, []
    for statement in (part.strip() for part in body.split(";")):
        if not statement:
            continue
        if found := re.fullmatch(r"d\.(\w+)\.set\((.+)\)", statement, re.S):
            fields.setdefault(found.group(1), []).append(plain(found.group(2)))
        elif found := re.fullmatch(r"d\.(\w+)\s*=\s*\{(.*)\}", statement, re.S):
            fields[found.group(1)] = [plain(item) for item in found.group(2).split(",") if item.strip()]
        elif found := re.fullmatch(r"d\.(\w+)\s*=\s*(.+)", statement, re.S):
            fields[found.group(1)] = plain(found.group(2))
        else:
            unread.append(restore(statement))
    return fields, unread


def full_description(card):
    """TEXT_STYLE = "full": every field of the card except TEXT_LEFT_OUT, one
    "field: value" line each."""
    return "\n".join(f"{name}: {', '.join(value) if isinstance(value, list) else value}"
                     for name, value in card["fields"].items() if name not in TEXT_LEFT_OUT)


# The card files write game icons as bracketed codes (alpharune's scripts/fetch_cards.py);
# the language model reads words, so each code is spelled out.
ICON_WORDS = {"M": "might", "E": "exhaust", "A": "1 power of any domain", "C": "1 power",
              "R": "1 Fury power", "G": "1 Calm power", "B": "1 Mind power",
              "O": "1 Body power", "P": "1 Chaos power", "Y": "1 Order power"}


def icon_to_words(match):
    code = match.group(1)
    if code.isdigit():
        return f" {code} energy "                         # [2] → "2 energy"
    return f" {ICON_WORDS.get(code, code)} "              # [Stun] → "Stun", [Assault 2] → "Assault 2"


def card_description(card):
    """What the language model reads for one card (see TEXT_STYLE)."""
    if TEXT_STYLE == "full":
        return full_description(card)
    if TEXT_STYLE != "clean":
        raise ValueError(f"TEXT_STYLE {TEXT_STYLE!r}: use 'full' or 'clean'")
    text = re.sub(r"\s*\[>\]", ":", card["text"])         # "[Action][>] ..." → "[Action]: ..."
    text = re.sub(r"\[([^\]]+)\]", icon_to_words, text)
    text = re.sub(r"\s+([,.:;])", r"\1", " ".join(text.split()))   # tidy the spaces
    if not TEXT_INCLUDES_STATS:
        return text
    # The stats come from the card file's own fields (printed outside the rules text
    # box), so the text model sees the same numbers as card_embedding = "attributes".
    numbers = card["numbers"]
    parts = [card["super_type"], card["type"]]
    if card["domains"]:
        parts.append("Domain " + " and ".join(card["domains"]))
    cost = []
    if "energy_cost" in numbers:
        cost.append(f"{numbers['energy_cost']} energy")
    if numbers.get("power_cost"):                         # one domain: "1 Calm power"; several: "2 power"
        domain = card["domains"][0] + " " if len(card["domains"]) == 1 else ""
        cost.append(f"{numbers['power_cost']} {domain}power")
    if cost:
        parts.append("Cost " + " and ".join(cost))
    if "might" in numbers:
        parts.append(f"Might {numbers['might']}")
    if numbers.get("might_bonus"):                        # gear: what the equipped unit gets
        parts.append(f"Equipped unit gets +{numbers['might_bonus']} might")
    if card["keywords"]:
        values = {"Assault": "assault_value", "Deflect": "deflect_value", "Shield": "shield_value"}
        parts.append("Keywords " + ", ".join(
            f"{k} {numbers[values[k]]}" if numbers.get(values.get(k, "")) else k for k in card["keywords"]))
    return (". ".join(p for p in parts if p) + ". " + text).strip()


def card_text_table(alpharune_dir):
    """(CARD_VOCAB + 2, F + D) float32 table indexed by card id: the attribute
    table (F columns, card_feature_table; TEXT_WITH_ATTRIBUTES) and the frozen text
    embedding of each card's description (TEXT_STYLE; D = 384 for TEXT_MODEL). With
    TEXT_WITH_ATTRIBUTES = False: the text embedding and the two row-kind flags
    ("no card / hidden", "token unit") that have no text. Computed once and cached
    in .cache/, keyed by the model and every card's description."""
    import hashlib
    cards = read_card_files(alpharune_dir)
    if not cards:
        raise ValueError(f"no card definitions found under {alpharune_dir}/src/cards")
    ids = sorted(i for i in cards if 1 <= i <= layout.CARD_VOCAB)
    unread = {i: cards[i]["unread"] for i in ids if cards[i]["unread"]}
    if TEXT_STYLE == "full" and unread:
        raise ValueError(f"card data the text embedding can't read (so it would be missing): {unread}")
    descriptions = [card_description(cards[i]) for i in ids]
    key = hashlib.sha1("\n".join([TEXT_MODEL, TEXT_STYLE, str(MAX_WORD_PIECES)] + descriptions).encode()).hexdigest()[:12]
    cache = os.path.join(CACHE_DIR, f"card_text_{key}.npy")
    if os.path.exists(cache):
        vectors = np.load(cache)
    else:
        from sentence_transformers import SentenceTransformer   # pip install sentence-transformers
        model = SentenceTransformer(TEXT_MODEL, device="cpu")
        model.max_seq_length = MAX_WORD_PIECES
        lengths = [len(model.tokenizer(text)["input_ids"]) for text in descriptions]
        too_long = [(ids[n], length) for n, length in enumerate(lengths) if length > MAX_WORD_PIECES]
        if too_long:
            raise ValueError(f"{len(too_long)} cards are longer than {MAX_WORD_PIECES} word pieces and "
                             f"would be cut off (card id, length): {too_long[:10]}")
        print(f"text embedding ({TEXT_STYLE}): {len(ids)} cards, longest {max(lengths)} word pieces "
              f"(limit {MAX_WORD_PIECES}): nothing cut off")
        vectors = model.encode(descriptions, normalize_embeddings=True).astype(np.float32)
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(cache, vectors)
    size = vectors.shape[1]
    text = np.zeros((layout.CARD_VOCAB + 2, size), dtype=np.float32)
    text[ids] = vectors
    text_names = [f"text:{i}" for i in range(size)]
    if TEXT_WITH_ATTRIBUTES:
        # The attribute table (with its row-kind flags) next to the text embedding,
        # so "text" = "attributes" + the rules text, and a comparison of the two
        # measures only what the rules text adds.
        attributes, attribute_names = card_feature_table(alpharune_dir)
        return np.concatenate([attributes, text], axis=1), attribute_names + text_names
    flags = np.zeros((layout.CARD_VOCAB + 2, 2), dtype=np.float32)
    flags[0, 0] = 1.0                                       # no card / hidden
    flags[layout.CARD_VOCAB + 1, 1] = 1.0                   # token unit
    return np.concatenate([text, flags], axis=1), text_names + ["row:none", "row:token"]
