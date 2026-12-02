"""What the model can know about each card from its definition: one feature
vector per card id, read from alpharune's card source files.

    table, names = card_feature_table(alpharune_dir)     # (CARD_VOCAB + 2, F), F names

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
        }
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
