"""See what the text card embedding (card_embedding = "text") thinks is similar.

For each card: the sentence the language model reads (rbml/cards.card_description)
and the cards whose text embeddings are closest to it (cosine similarity, 1 = same
meaning). Use it to check that the embedding makes sense, and to pick functionally
similar cards for substitution tests (an unseen card swapped in for one it resembles).

    python scripts/inspect_text_embeddings.py                    # every card, 5 nearest each
    python scripts/inspect_text_embeddings.py --card 312         # one card, by id
    python scripts/inspect_text_embeddings.py --card "Stun"      # cards whose text contains "Stun"
    python scripts/inspect_text_embeddings.py --top 10 --csv neighbours.csv

This reads only the card files and the cached embedding table (made on first
use, like in training); it plays no games.
"""
import argparse
import csv
import glob
import os
import re

import numpy as np

from rbml.cards import card_description, card_text_table, read_card_files
from rbml.config import Config


def card_names(alpharune_dir):
    """Card id → its name, where the card file states one (else "")."""
    names = {}
    for path in glob.glob(os.path.join(alpharune_dir, "src", "cards", "**", "*.cpp"), recursive=True):
        with open(path) as file:
            source = file.read()
        number = re.search(r"\bd\.id = (\d+);", source)
        name = re.search(r'\bd\.name = (?:R"RB\((.*?)\)RB"|"(.*?)");', source, re.S)
        if number:
            names[int(number.group(1))] = (name.group(1) or name.group(2)) if name else ""
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--card", default="", help="a card id, or words its description contains (default: every card)")
    parser.add_argument("--top", type=int, default=5, help="how many nearest cards to show")
    parser.add_argument("--csv", default="", help="also write card, neighbour, similarity rows here")
    parser.add_argument("--alpharune_dir", default=Config().alpharune_dir)
    args = parser.parse_args()

    cards = read_card_files(args.alpharune_dir)
    table, feature_names = card_text_table(args.alpharune_dir)
    # Only the language-model columns, found by name: with TEXT_WITH_ATTRIBUTES the
    # attribute columns come first, and they aren't part of the text embedding.
    text_columns = [n for n, name in enumerate(feature_names) if name.startswith("text:")]
    ids = sorted(i for i in cards if 1 <= i < table.shape[0] - 1)
    vectors = table[np.ix_(ids, text_columns)]     # normalized, so a dot product is the cosine
    similarity = vectors @ vectors.T
    names = card_names(args.alpharune_dir)
    label = lambda i: f"{i} {names.get(i, '')}".strip()

    if args.card.isdigit():
        chosen = [i for i in ids if i == int(args.card)]
    elif args.card:
        chosen = [i for i in ids if args.card.lower() in card_description(cards[i]).lower()]
    else:
        chosen = ids
    if not chosen:
        raise SystemExit(f"no card matches {args.card!r}")

    rows = []
    for card in chosen:
        row = ids.index(card)
        order = [j for j in np.argsort(-similarity[row]) if j != row][:args.top]
        print(f"\n[{label(card)}]  {card_description(cards[card])}")
        for j in order:
            other = ids[j]
            print(f"   {similarity[row, j]:.2f}  [{label(other)}]  {card_description(cards[other])}")
            rows.append((card, names.get(card, ""), other, names.get(other, ""), round(float(similarity[row, j]), 4)))

    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["card_id", "card_name", "neighbour_id", "neighbour_name", "similarity"])
            writer.writerows(rows)
        print(f"\nwrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
