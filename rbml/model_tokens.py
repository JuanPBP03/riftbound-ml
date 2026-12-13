"""The token model: tokens + attention + action pointers.

The forward pass, in four steps (one method each):

  1. make_tokens     every row of every token table → a 64-number token;
                     global numbers + legends → one extra "global" token
     pack            each game's real tokens moved to the front, padding cut
  2. encode          attention over all tokens (padding ignored)
  3. score_actions   for each action: [summary, its features, the units it points at,
                     and (optional) its own view of the board] → one score
  4. value           the global token's final vector → how good the position is
                     (with value_sees_choice: + the average of the options' summaries)

Building blocks:
  CardEmbedding  card id → 32 numbers   (config.card_embedding: a learned row per
                 card, or computed from the card's attributes or text)
  TokenInput     one token type's row → 64 numbers
"""
import torch
import torch.nn as nn

from rbml import observation_layout as layout
from rbml.model import mean_of_options, squash

TOKEN_SIZE = 64          # length of every token inside the encoder
CARD_EMBEDDING_SIZE = 32
ATTENTION_HEADS = 4
ATTENTION_LAYERS = 2
ACTION_SUMMARY_SIZE = 64
TOKEN_UNIT_ID = layout.CARD_VOCAB + 1    # card-table row for token units (they have no card id)


class CardEmbedding(nn.Module):
    """Card id → vector. Row 0 = no card / unknown, rows 1..2048 = cards,
    row 2049 = token unit. Two variants (config.card_embedding):

      "id"          a learned table: one free row per card. A card's row only
                    learns from games where that card shows up, and says
                    nothing about cards the model hasn't seen.
      "attributes"  computed from what the card's definition says (rbml/cards.py:
                    type, domains, costs, might, keywords, effect terms like
                    [Stun], "+N might") by a small network shared by all cards.
                    Cards with similar attributes start out similar, and what
                    the model learns about one carries over to the others.

      "text"        the same, with a frozen language-model embedding of each
                    card's text in place of the attribute table
                    (rbml/cards.card_text_table), and the same network on top."""

    def __init__(self, kind="id", alpharune_dir=None):
        super().__init__()
        self.kind = kind
        if kind == "id":
            self.table = nn.Embedding(layout.CARD_VOCAB + 2, CARD_EMBEDDING_SIZE)
        elif kind in ("attributes", "text"):
            # Both: a fixed table of numbers per card, then the same small network
            # (so a comparison differs only in the table). "text": the table is a
            # frozen language-model embedding of each card's text (TEXT_STYLE in cards.py).
            from rbml.cards import card_feature_table, card_text_table
            make_table = card_feature_table if kind == "attributes" else card_text_table
            table, self.feature_names = make_table(alpharune_dir)
            # Saved with the model, so a checkpoint always plays with the table it learned on.
            self.register_buffer("features", torch.as_tensor(table))
            self.encoder = nn.Sequential(nn.Linear(table.shape[1], 64), nn.ReLU(),
                                         nn.Linear(64, CARD_EMBEDDING_SIZE))
            self.cached_table, self.cache_key = None, None
        else:
            raise ValueError(f"card_embedding {kind!r}: use 'id', 'attributes' or 'text'")

    def forward(self, card_ids):
        if self.kind == "id":
            return self.table(card_ids.long())
        return nn.functional.embedding(card_ids.long(), self.embedding_table())

    def embedding_table(self):
        """Every card's embedding at once (2050 rows). Cheap next to a training
        batch, but most of the work in a one-game forward pass (a snapshot
        opponent's move, an audit), so without gradients it's kept until the
        weights change: an optimizer step or a load bumps each parameter's
        version counter, and moving the model changes where its data lives."""
        if torch.is_grad_enabled():
            return self.encoder(self.features)              # training: gradients must flow
        key = tuple((p.data_ptr(), p._version) for p in self.encoder.parameters()) + (self.features.data_ptr(),)
        if key != self.cache_key:
            self.cached_table, self.cache_key = self.encoder(self.features), key
        return self.cached_table


class TokenInput(nn.Module):
    """Turns one token type's rows into TOKEN_SIZE-number tokens.

    Card-id columns are looked up in the (shared) card table; the other
    columns are squashed numbers; together they go through one linear layer.
    Each token type has its own TokenInput because the row widths differ."""

    def __init__(self, columns, card_embedding, ignore=()):
        super().__init__()
        self.id_columns = layout.card_id_columns(columns)
        # `ignore`: columns this model doesn't read (newer ones an older setup lacks)
        self.number_columns = [i for i in range(len(columns))
                               if i not in self.id_columns and columns[i] not in ignore]
        # The same column lists as tensors that move to the GPU with the model:
        # indexing a GPU tensor with a Python list copies the list over first,
        # and waits for the GPU each time (non-persistent: not in checkpoints).
        self.register_buffer("id_index", torch.tensor(self.id_columns), persistent=False)
        self.register_buffer("number_index", torch.tensor(self.number_columns), persistent=False)
        self.card_embedding = card_embedding
        input_size = len(self.id_columns) * CARD_EMBEDDING_SIZE + len(self.number_columns)
        self.linear = nn.Linear(input_size, TOKEN_SIZE)

    def forward(self, rows, card_ids):
        # rows: (batch, n_rows, n_columns); card_ids: (batch, n_rows, n_id_columns)
        embedded_ids = self.card_embedding(card_ids).flatten(-2)    # (batch, n_rows, n_ids × 32)
        numbers = squash(rows.index_select(-1, self.number_index))  # (batch, n_rows, n_numbers)
        return self.linear(torch.cat([embedded_ids, numbers], dim=-1))


class TokenAttention(nn.Module):
    def __init__(self, cross_attention=True, value_sees_choice=False, card_embedding="id", alpharune_dir=None,
                 delayed_tokens=False, moves_in_steps=False):
        super().__init__()
        # The token types this model reads: every one, except optional types
        # not switched on (layout.OPTIONAL_TOKEN_TYPES).
        switched_on = {"delayed_tokens": delayed_tokens}
        self.token_types = {name: spec for name, spec in layout.TOKEN_TYPES.items()
                            if switched_on.get(layout.OPTIONAL_TOKEN_TYPES.get(name), True)}
        self.use_cross_attention = cross_attention
        self.value_sees_choice = value_sees_choice
        # Shared by every token type, the legends and the actions:
        self.card_embedding = CardEmbedding(card_embedding, alpharune_dir)

        # Step 1: one input layer per token type, plus one for the global token
        self.token_inputs = nn.ModuleDict({
            name: TokenInput(columns, self.card_embedding,
                             ignore=() if moves_in_steps or name != "units" else ("moving_now",))
            for name, (_, columns) in self.token_types.items()})
        self.global_input = nn.Linear(layout.GLOBAL_SIZE + 2 * CARD_EMBEDDING_SIZE, TOKEN_SIZE)

        # Step 2: the attention encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=TOKEN_SIZE, nhead=ATTENTION_HEADS, dim_feedforward=2 * TOKEN_SIZE,
            dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=ATTENTION_LAYERS,
                                             enable_nested_tensor=False)

        # Step 3: actions
        self.action_number_positions = [p for p in range(layout.ACTION_FEATURE_SIZE)
                                        if p not in layout.ACTION_CARD_ID_POSITIONS]
        # As tensors on the model's device (see TokenInput).
        self.register_buffer("action_id_index", torch.tensor(layout.ACTION_CARD_ID_POSITIONS), persistent=False)
        self.register_buffer("action_number_index", torch.tensor(self.action_number_positions), persistent=False)
        action_input_size = (len(layout.ACTION_CARD_ID_POSITIONS) * CARD_EMBEDDING_SIZE
                             + len(self.action_number_positions))
        self.action_encoder = nn.Sequential(nn.Linear(action_input_size, ACTION_SUMMARY_SIZE), nn.ReLU())
        pointed_size = len(layout.POINTER_ROLES) * TOKEN_SIZE
        scorer_input_size = TOKEN_SIZE + ACTION_SUMMARY_SIZE + pointed_size
        if self.use_cross_attention:
            # Each action's summary asks "which tokens matter for me?" and gets
            # back a weighted mix of the encoded tokens: its own view of the board.
            self.board_view = nn.MultiheadAttention(
                embed_dim=TOKEN_SIZE, num_heads=ATTENTION_HEADS, batch_first=True)
            scorer_input_size += TOKEN_SIZE
        self.action_scorer = nn.Sequential(
            nn.Linear(scorer_input_size, 128), nn.ReLU(), nn.Linear(128, 1))

        # Step 4: value
        value_input_size = TOKEN_SIZE + (ACTION_SUMMARY_SIZE if value_sees_choice else 0)
        self.value_head = nn.Sequential(nn.Linear(value_input_size, 128), nn.ReLU(), nn.Linear(128, 1))

    # ── The forward pass ─────────────────────────────────────────────────────

    def forward(self, observation):
        tokens, token_mask, units_start = self.make_tokens(observation)
        tokens, token_mask, packed_position = self.pack(tokens, token_mask)
        encoded = self.encode(tokens, token_mask)                    # (batch, n_tokens, 64)
        summary = encoded[:, 0]                                      # the global token
        num_units = observation["units"].shape[1]
        unit_vectors = self.unit_vectors(encoded, packed_position, units_start, num_units)
        action_summaries = self.encode_actions(observation["actions"])          # (batch, 64, 64)
        action_scores = self.score_actions(observation, summary, action_summaries, unit_vectors,
                                           encoded, token_mask)
        value_input = summary
        if self.value_sees_choice:                                   # + the options' average
            value_input = torch.cat([summary, mean_of_options(action_summaries, observation["mask"])], -1)
        value = self.value_head(value_input).squeeze(-1)             # (batch,)
        return action_scores, value

    # ── Step 1 ───────────────────────────────────────────────────────────────

    def make_tokens(self, observation):
        """All parts → one token sequence (batch, n_tokens, 64), its mask, and
        where the unit tokens start. Order: global, then the token types in order."""
        global_token = self.make_global_token(observation)              # (batch, 1, 64)
        batch_size = global_token.shape[0]
        sequence = [global_token]
        mask = [torch.ones(batch_size, 1, dtype=torch.bool, device=global_token.device)]
        position, units_start = 1, None

        for name, (_, columns) in self.token_types.items():
            rows = observation[name]
            card_ids = self.card_ids_of(name, rows, columns, self.token_inputs[name].id_index)
            tokens = self.token_inputs[name](rows, card_ids)
            if name == "units":
                units_start = position
            sequence.append(tokens)
            mask.append(observation[f"{name}_mask"])
            position += rows.shape[1]
        return torch.cat(sequence, dim=1), torch.cat(mask, dim=1), units_start

    @staticmethod
    def pack(tokens, token_mask):
        """Move each game's real tokens to the front (keeping their order) and
        cut the sequence to the most real tokens any game in the batch has.

        Each token table is padded to its own longest in the batch, so a game
        with many units and another with many zone cards make everyone carry
        both: typically more than half of the sequence is padding. Attention
        ignores padding and doesn't depend on token order, so the results are
        the same (to rounding) with much less work: attention's cost grows
        with the square of the sequence length.

        Returns the packed tokens and mask, and packed_position: (batch, n_tokens)
        where each original token went. The global token stays first."""
        # Stable sort on "is padding": real tokens first, in their original order.
        order = torch.argsort((~token_mask).to(torch.int8), dim=1, stable=True)
        packed_position = torch.empty_like(order)
        packed_position.scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order))
        length = int(token_mask.sum(dim=1).max())                    # one GPU→CPU copy
        order = order[:, :length]
        tokens = tokens.gather(1, order.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        return tokens, token_mask.gather(1, order), packed_position

    @staticmethod
    def unit_vectors(encoded, packed_position, units_start, num_units):
        """The encoded vector of each unit row, (batch, num_units, 64), found
        through packing. Padding unit rows get an arbitrary vector: pointers
        only ever point at real units."""
        positions = packed_position[:, units_start:units_start + num_units].clamp(max=encoded.shape[1] - 1)
        return encoded.gather(1, positions.unsqueeze(-1).expand(-1, -1, encoded.shape[-1]))

    def make_global_token(self, observation):
        """Game numbers + both legends' card embeddings → the single global token."""
        legends = self.card_embedding(observation["legends"]).flatten(-2)   # (batch, 64)
        global_input = torch.cat([squash(observation["global"]), legends], dim=-1)
        token = self.global_input(global_input)
        return token.unsqueeze(1)

    @staticmethod
    def card_ids_of(name, rows, columns, id_index):
        """The card-id columns (id_index) of a token table. Token units have no card id
        (it reads 0, like an empty slot), so they get their own card-table row."""
        card_ids = rows.index_select(-1, id_index)
        if name == "units":
            is_token = rows[..., columns.index("is_token")] > 0
            own_id = card_ids[..., 0]
            card_ids = card_ids.clone()
            card_ids[..., 0] = torch.where(is_token, torch.full_like(own_id, TOKEN_UNIT_ID), own_id)
        return card_ids

    # ── Step 2 ───────────────────────────────────────────────────────────────

    def encode(self, tokens, token_mask):
        """Attention over all tokens. PyTorch's padding mask means 'ignore', hence ~."""
        return self.encoder(tokens, src_key_padding_mask=~token_mask)

    # ── Step 3 ───────────────────────────────────────────────────────────────

    def score_actions(self, observation, summary, action_summaries, unit_vectors, encoded, token_mask):
        """One score per action row from [summary, action features, pointed-at units,
        and the action's own view of the board if cross-attention is on]."""
        pointed = self.pointed_unit_vectors(observation["action_target"], unit_vectors)
        summary_per_action = summary.unsqueeze(1).expand(-1, action_summaries.shape[1], -1)
        parts = [summary_per_action, action_summaries, pointed]
        if self.use_cross_attention:
            parts.append(self.action_board_view(action_summaries, encoded, token_mask))
        scorer_input = torch.cat(parts, dim=-1)
        return self.action_scorer(scorer_input).squeeze(-1)                     # (batch, 64)

    def action_board_view(self, action_summaries, encoded, token_mask):
        """Cross-attention: queries = the actions, keys/values = the encoded tokens.
        Output: one 64-number board view per action, (batch, 64, 64).
        Padding tokens are ignored (~ again: PyTorch's mask means 'ignore').
        The global token is always real, so no action ever has nothing to look at."""
        board_view, _ = self.board_view(
            query=action_summaries, key=encoded, value=encoded,
            key_padding_mask=~token_mask, need_weights=False)
        return board_view

    def encode_actions(self, actions):
        """Each option row: card ids embedded, the rest squashed."""
        card_ids = actions.index_select(-1, self.action_id_index)
        embedded = self.card_embedding(card_ids).flatten(-2)
        numbers = squash(actions.index_select(-1, self.action_number_index))
        return self.action_encoder(torch.cat([embedded, numbers], dim=-1))

    @staticmethod
    def pointed_unit_vectors(pointers, unit_vectors):
        """For each action and role, fetch the encoded vector of the unit it
        points at (zeros where the pointer is -1). Output: (batch, 64, 6 × 64)."""
        rows = pointers.clamp(min=0).flatten(1)                       # (batch, 64 × 6)
        index = rows.unsqueeze(-1).expand(-1, -1, unit_vectors.shape[-1])
        fetched = torch.gather(unit_vectors, 1, index)                # (batch, 64 × 6, 64)
        fetched = fetched.view(*pointers.shape, -1)                   # (batch, 64, 6, 64)
        fetched = fetched * (pointers >= 0).unsqueeze(-1)             # "none" → zeros
        return fetched.flatten(-2)                                    # (batch, 64, 384)
