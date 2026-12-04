// env.cpp — Python bindings for the alpharune Riftbound engine.
//
// Exposes one class, riftbound_py.Env, that holds a single game and lets
// Python drive it one decision at a time:
//
//     env = riftbound_py.Env()
//     env.reset(deck1_path, deck2_path, seed)
//     while not env.done():
//         p     = env.current_player()          # 0 or 1
//         obs   = env.observation(p)            # float32[10944]
//         feats = env.legal_action_features()   # float32[n_legal, 25]
//         env.step(chosen_index)                # 0 <= index < n_legal
//     env.winner()                              # 0, 1, or -1 (draw / no winner)
//
// Built-in opponents: env.agent_choose(spec) asks one of alpharune's own
// agents what it would play for whoever must decide now, and returns that
// index; pass it to env.step(). `spec` uses the same names as alpharune's
// command-line program:
//     "random"                          uniform over legal moves
//     "random-player" / "random-player:pass=0.2"
//                                       random, but passes less often
//     "scripted"                        alpharune's rule-based agent
//     "ismcts:sims=20"                  honest search (sees only what it may)
//     "ismcts:sims=20,world=perfect"    search that sees hidden cards
//     "mcts:sims=20"                    perfect-information search (cheats)
//
// Everything here is a thin layer over alpharune's GameEngine step API
// (beginGame / currentStep / applyChoice / stepResult), its ML feature
// extractors (ml::extractStateFeatures, ml::featurizeAction) and its agents
// (each one's selectAction, exactly as the engine's own runGame calls it).
// No game logic lives in this file.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "agents/mcts_agent.h"
#include "agents/random_agent.h"
#include "agents/random_player_agent.h"
#include "agents/scripted_agent.h"
#include "cards/card_registry.h"
#include "core/card_db.h"
#include "core/events.h"
#include "engine/game_engine.h"
#include "engine/knowledge_tracker.h"
#include "engine/prompt_description.h"
#include "ml/feature_extractor.h"
#include "rules/deck_validator.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace riftbound;

namespace {

// ─── Card table ──────────────────────────────────────────────────────────────
// The engine looks every card up in a shared table: CardRegistry holds the
// card classes (behaviour), CardDB their data (cost, might, keywords...).
// Cards never change, so one table is built per process and shared by every
// Env, exactly as alpharune's own OpenSpiel layer does in sharedCards().
struct Cards {
    CardRegistry registry;
    CardDB db;
};

const Cards& cards() {
    static const Cards* const instance = [] {
        auto* c = new Cards();
        c->registry.loadAll();
        c->db.buildFromClasses(c->registry);
        return c;
    }();
    return *instance;
}

// Player ids in the engine are Player1 / Player2; Python sees 0 / 1.
int toIndex(PlayerId p) {
    if (p == PlayerId::Player1) return 0;
    if (p == PlayerId::Player2) return 1;
    return -1;
}

PlayerId fromIndex(int i) {
    if (i == 0) return PlayerId::Player1;
    if (i == 1) return PlayerId::Player2;
    throw std::invalid_argument("player must be 0 or 1");
}

// ─── Agent specs ─────────────────────────────────────────────────────────────
// Parses the same agent names as alpharune's command-line program
// (src/main.cpp, parseAgentSpec), plus "scripted".
struct AgentSpec {
    std::string kind;          // random | random-player | scripted | mcts | ismcts
    double pass = kDefaultPassProbability;  // random-player
    int sims = 0;              // mcts / ismcts
    bool perfect = false;      // ismcts world=perfect
};

AgentSpec parseSpec(const std::string& s) {
    AgentSpec out;
    const auto colon = s.find(':');
    out.kind = s.substr(0, colon);
    const std::string opts = colon == std::string::npos ? "" : s.substr(colon + 1);

    if (out.kind == "random-player") {
        out.pass = parseRandomPlayerOptions(opts);   // alpharune's own parser
        return out;
    }
    if (out.kind == "random" || out.kind == "scripted") {
        if (!opts.empty())
            throw std::invalid_argument("agent '" + out.kind + "' takes no options");
        return out;
    }
    if (out.kind != "mcts" && out.kind != "ismcts")
        throw std::invalid_argument(
            "unknown agent '" + s + "'; expected random, random-player[:pass=P], "
            "scripted, mcts:sims=N or ismcts:sims=N[,world=sampled|perfect]");

    // key=value pairs separated by commas.
    size_t i = 0;
    while (i < opts.size()) {
        size_t comma = opts.find(',', i);
        if (comma == std::string::npos) comma = opts.size();
        const std::string pair = opts.substr(i, comma - i);
        const auto eq = pair.find('=');
        if (eq == std::string::npos)
            throw std::invalid_argument("agent '" + s + "': bad option '" + pair + "'");
        const std::string key = pair.substr(0, eq), val = pair.substr(eq + 1);
        if (key == "sims") {
            size_t used = 0;
            try { out.sims = std::stoi(val, &used); } catch (...) { used = 0; }
            if (used == 0 || used != val.size())
                throw std::invalid_argument("agent '" + s + "': sims must be a whole number");
        } else if (key == "world" && out.kind == "ismcts") {
            if (val == "perfect") out.perfect = true;
            else if (val == "sampled") out.perfect = false;
            else throw std::invalid_argument("agent '" + s + "': world must be sampled or perfect");
        } else {
            throw std::invalid_argument("agent '" + s + "': unknown option '" + key + "'");
        }
        i = comma + 1;
    }
    if (out.sims <= 0)
        throw std::invalid_argument("agent '" + s + "' needs sims=N (N >= 1)");
    return out;
}

// ─── Board units ─────────────────────────────────────────────────────────────
// One row per unit in either base or on any battlefield. Column order:
// Columns of Env::delayed_abilities(): one row per delayed ability still waiting.
const std::vector<std::string> kDelayedColumns = {
    "card_id",         // the card that made it (Imperial Decree, Deadly Flourish, ...)
    "mine",            // 1 if the observing player controls it
    "watches_me",      // 1 if it waits for the observing player's events
    "ends_this_turn",  // 1 if it expires at the end of this turn
    "until_fired",     // 1 if it never expires, only fires ("at your next Main Phase")
    "repeats",         // 1 if it fires on every matching event, not just once
    "about_a_unit",    // 1 if it is about one object ("when IT dies")
};

const std::vector<std::string> kUnitColumns = {
    "mine",            // 1 if controlled by the observing player
    "location",        // 0 = base, 1..4 = battlefield slot 1..4
    "card_id",         // card definition id; 0 if hidden, a token, or out of range
    "is_token",        // 1 for token units (they have no card id)
    "hidden",          // 1 if the observer cannot see which card this is
    "might", "base_might", "damage", "temp_might",
    "exhausted", "stunned",
    "combat_role",     // 0 none, 1 attacker, 2 defender
    "gear_id",         // card id of attached gear (lowest id if several), else 0
    "assault", "shield", "deflect",
    "buffs", "temp_buffs",
    "tank", "backline", "ganking",
};

float cardIdOrZero(CardDefId id) {
    if (id == kInvalidId) return 0.0f;
    const uint32_t n = id.raw();
    return (n >= 1 && n <= static_cast<uint32_t>(ml::kCardVocabSize)) ? static_cast<float>(n) : 0.0f;
}

// Same choice as the extractor's representativeGear: the lowest card id attached.
CardDefId attachedGear(const GameState& state, const GameObject& unit) {
    CardDefId gear;
    for (auto attached : unit.attachments) {
        if (!state.objectExists(attached)) continue;
        const CardDefId c = state.getObject(attached).card_def_id;
        if (gear == kInvalidId || (c != kInvalidId && cardIdOrZero(c) < cardIdOrZero(gear))) gear = c;
    }
    return gear;
}

int64_t objectIdOrMinusOne(GameObjectId id) {
    return id == kInvalidId ? -1 : static_cast<int64_t>(id.raw());
}

// ─── Our own action rows (legal_action_rows) ─────────────────────────────────
// alpharune's ML features (featurizeAction, 25 numbers) leave out the answer of
// a card's question (yes / no, a mode, a place), which cards a mulligan sets
// aside and what a chosen non-unit object is, so many options came out
// identical. These rows are built here from each Intent and the decision's
// Prompt instead. Card ids follow the observation's convention (1..2048,
// 0 = none or not visible to the deciding player).

constexpr int kNumIntentTypes = static_cast<int>(IntentType::Concede) + 1;   // 22
constexpr int kNumPromptKinds = static_cast<int>(PromptKind::Count);           // 37
const std::vector<std::string> kRoleNames = {"action", "yes", "no", "value", "object",
                                             "named_card", "chain_item"};
const std::vector<std::string> kPlaceNames = {"base", "battlefield_1", "battlefield_2",
                                              "battlefield_3", "battlefield_4"};
// Where a chosen object is (zones grouped by what matters for a choice)
const std::vector<std::string> kZoneNames = {"hand", "base", "battlefield", "trash", "chain",
                                             "deck", "other"};
const std::vector<std::string> kPlaySourceNames = {"hand", "trash", "banishment", "champion_zone",
                                                   "hidden", "chain", "main_deck"};

std::vector<std::string> actionRowColumns() {
    std::vector<std::string> c;
    for (int i = 0; i < kNumIntentTypes; ++i) c.push_back(std::string("type_") + toString(static_cast<IntentType>(i)));
    for (int i = 0; i < kNumPromptKinds; ++i) {
        std::string kind = toString(static_cast<PromptKind>(i));
        std::replace(kind.begin(), kind.end(), ' ', '_');
        c.push_back("prompt_" + kind);
    }
    for (const auto& r : kRoleNames) c.push_back("role_" + r);
    c.push_back("value");               // the answer's number (a mode, X, ...), -1 = none
    c.push_back("declines");            // 1 for the "no" of a yes/no
    c.push_back("ability_index");       // which of the source's activated abilities (0 = first)
    for (const auto& p : kPlaceNames) c.push_back("place_" + p);   // where it puts something
    for (const char* id : {"card_id", "ability_source_id", "target1_id", "target2_id", "moved_unit_id",
                           "chosen_object_id", "named_card_id", "mulligan1_id", "mulligan2_id",
                           "asking_card_id", "granted_ability_id"})
        c.push_back(id);
    c.push_back("chosen_mine");         // the chosen object is the deciding player's
    c.push_back("chosen_exhausted");
    for (const auto& z : kZoneNames) c.push_back("chosen_in_" + z);
    c.push_back("alternative_cost");
    c.push_back("location_cost");
    for (const auto& p : kPlaySourceNames) c.push_back("played_from_" + p);
    return c;
}

// Object ids per action (-1 = none), for pointers and for splitting choices
// into steps (rbml/choices.py).
const std::vector<std::string> kActionObjectColumns = {
    "source", "target1", "target2", "moved_unit", "chosen", "asking", "mulligan1", "mulligan2"};

int zoneGroup(ZoneType zone) {
    switch (zone) {
        case ZoneType::Hand: return 0;
        case ZoneType::Base: return 1;
        case ZoneType::BattlefieldZone: return 2;
        case ZoneType::Trash: return 3;
        case ZoneType::Chain: return 4;
        case ZoneType::MainDeck: case ZoneType::RuneDeck: return 5;
        default: return 6;
    }
}

// 0 = base, 1..4 = battlefield slot 1..4 (a battlefield's id is its slot), -1 = none.
int placeOf(const std::optional<LocationId>& where) {
    if (!where.has_value()) return -1;
    if (std::holds_alternative<BaseLocation>(*where)) return 0;
    const auto& bf = std::get<BattlefieldLocation>(*where);
    const int slot = static_cast<int>(bf.id.raw());
    return slot >= 0 && slot < 4 ? slot + 1 : -1;
}

// The place a "where" answer names, read from the asking code's label: alpharune
// numbers these answers differently from card to card ("Base", "Battlefield #1",
// "... battlefield #0", or the battlefield's name), so the words are the one
// consistent source.
int placeFromLabel(const GameState& state, const std::string& label) {
    std::string lower = label;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) { return std::tolower(ch); });
    const auto hash = lower.rfind('#');
    if (hash != std::string::npos && hash + 1 < lower.size() && std::isdigit(static_cast<unsigned char>(lower[hash + 1]))) {
        const int slot = std::stoi(lower.substr(hash + 1));
        return slot >= 0 && slot < 4 ? slot + 1 : -1;
    }
    for (size_t i = 0; i < state.battlefields.size() && i < 4; ++i) {
        const GameObjectId card = state.battlefields[i].card_object_id;
        if (card != kInvalidId && state.objectExists(card)) {
            const std::string name = state.getObject(card).name.get();
            if (!name.empty() && label.find(name) != std::string::npos) return static_cast<int>(i) + 1;
        }
    }
    if (lower.find("base") != std::string::npos) return 0;
    return -1;
}

float visibleCard(const GameState& state, GameObjectId id, PlayerId viewer) {
    if (id == kInvalidId || !state.objectExists(id) || !knowledge::identityVisible(state, id, viewer))
        return 0.0f;
    return cardIdOrZero(state.getObject(id).card_def_id);
}

}  // namespace

// ─── Env ─────────────────────────────────────────────────────────────────────

class Env {
public:
    Env() { cards(); }  // build the card table up front

    // Start a new game. Deck paths point at alpharune deck lists (.txt).
    // A seed of 0 means "random"; any other seed replays identically.
    // Seeds are kept to 31 bits, as alpharune's own game runner does, because
    // the ISMCTS bot passes the seed to OpenSpiel as an int.
    void reset(const std::string& deck1_path, const std::string& deck2_path,
               uint64_t seed) {
        const DeckSubmission& d1 = deck(deck1_path);
        const DeckSubmission& d2 = deck(deck2_path);
        if (seed == 0) seed = std::random_device{}();
        seed &= 0x7FFFFFFFu;
        if (seed == 0) seed = 1;

        // A fresh engine per game. Order matters: the engine keeps a
        // reference to the event bus, so the old engine is destroyed first
        // and the bus is created before the new engine.
        bots_ = {};
        engine_.reset();
        bus_ = std::make_unique<EventBus>();
        engine_ = std::make_unique<GameEngine>(cards().db, *bus_,
                                               cards().registry);
        engine_->setMatchFormat(MatchFormat::BestOf1);
        engine_->beginGame(d1, d2, seed);
        deck_paths_ = {deck1_path, deck2_path};
        seed_ = seed;
        decisions_ = 0;
    }

    // Ask one of alpharune's built-in agents (see the list at the top of this
    // file) what it would play for the player who must decide now. Returns
    // the index; does not apply it, so pass the result to step().
    //
    // This is the same call the engine's own runGame makes at every
    // decision: agent->selectAction(state, legal). One agent per seat per
    // game, created on first use (and re-created if that seat's spec
    // changes). The search agents keep their own OpenSpiel copy of the game
    // in sync by replaying the moves made since their last call, so an
    // agent can be asked at some decisions and not others.
    //
    // `agent_seed` drives the agent's own randomness (random picks, search
    // tie-breaks); each seat gets a different one derived from it.
    int agent_choose(const std::string& spec, uint64_t agent_seed) {
        if (done()) throw std::runtime_error("agent_choose() called on a finished game");
        const StepResult& step = engine().currentStep();
        const int seat = toIndex(step.perspective);
        if (seat < 0) throw std::logic_error("no deciding player");

        Bot& bot = bots_[seat];
        if (!bot.agent || bot.spec != spec) {
            bot = makeBot(spec, agent_seed * 2 + 1 + static_cast<uint64_t>(seat));
        }

        int index = -1;
        if (bot.scripted) {
            index = bot.scripted->selectIndex(engine().state(), step.legal);
        } else {
            const Intent chosen = bot.agent->selectAction(engine().state(), step.legal);
            if (bot.ismcts) index = bot.ismcts->lastSearch().chosen;
            if (index < 0 || index >= static_cast<int>(step.legal.size())) {
                // Map the returned move back to its position in the list.
                // Intent's == is designed for exactly this lookup.
                index = -1;
                for (size_t i = 0; i < step.legal.size(); ++i)
                    if (step.legal[i] == chosen) { index = static_cast<int>(i); break; }
            }
        }
        if (index < 0 || index >= static_cast<int>(step.legal.size()))
            throw std::logic_error("agent '" + spec + "' returned a move that is not legal");
        return index;
    }

    // Is the game over (finished, or stopped by an engine error)?
    bool done() const { return engine().isStepDone(); }

    // Who must decide now: 0 or 1. -1 once the game is over.
    // NOT always the turn player: the opponent decides chain priority,
    // showdown focus, combat damage, their own triggers, and so on.
    int current_player() const {
        if (done()) return -1;
        return toIndex(engine().currentStep().perspective);
    }

    // Number of legal choices at the current decision (0 once done).
    int num_legal() const {
        if (done()) return 0;
        return static_cast<int>(engine().currentStep().legal.size());
    }

    // Apply choice `index` (0 <= index < num_legal()). The engine then runs
    // the rules automatically until the next decision or the end of the game.
    void step(int index) {
        if (done()) throw std::runtime_error("step() called on a finished game");
        if (index < 0 || index >= num_legal())
            throw std::out_of_range("action index out of range");
        engine_->applyChoice(index);
        ++decisions_;
    }

    // The masked observation for `player` (0 or 1): alpharune's state
    // feature vector, ml::kStateFeatureDim floats. Hidden information (the
    // opponent's hand and deck, facedown cards) is not included, and the
    // vector is written from that player's point of view ("self" vs "opp").
    py::array_t<float> observation(int player) const {
        std::vector<float> features;
        ml::extractStateFeatures(engine().state(), fromIndex(player),
                                 cards().db, features);
        py::array_t<float> out(static_cast<py::ssize_t>(features.size()));
        std::copy(features.begin(), features.end(), out.mutable_data());
        return out;
    }

    // One row of ml::kActionFeatureDim (25) floats per legal choice, in the
    // same order as the indices step() takes. Shape: (num_legal(), 25).
    py::array_t<float> legal_action_features() const {
        const int dim = ml::kActionFeatureDim;
        const int n = num_legal();
        py::array_t<float> out({n, dim});
        if (n == 0) return out;
        float* data = out.mutable_data();
        const auto& legal = engine().currentStep().legal;
        const GameState& state = engine().state();
        for (int i = 0; i < n; ++i) {
            std::vector<float> f = ml::featurizeAction(legal[i], state);
            if (static_cast<int>(f.size()) != dim)
                throw std::logic_error("unexpected action feature size");
            std::copy(f.begin(), f.end(), data + static_cast<size_t>(i) * dim);
        }
        return out;
    }

    // Every unit on the board (both bases, every battlefield) as seen by
    // `player`: returns (features float32[n, len(unit_columns())],
    // object_ids int64[n]). Unlike observation(), nothing is cut off at the
    // top 3 units. A unit whose identity `player` cannot see gets card_id 0,
    // hidden 1, and all its other stats zeroed (they could reveal it).
    // object_ids identify each unit within this game, for matching against
    // legal_action_objects(); they mean nothing across games.
    py::tuple board_units(int player) const {
        const GameState& state = engine().state();
        const PlayerId observer = fromIndex(player);
        const int num_battlefields = std::min<int>(4, static_cast<int>(state.battlefields.size()));
        const size_t num_cols = kUnitColumns.size();

        std::vector<float> rows;
        std::vector<int64_t> ids;
        for (const auto& [object_id, unit] : state.objects) {
            if (!unit.location.has_value() || !unit.isUnit()) continue;
            if (unit.controller != PlayerId::Player1 && unit.controller != PlayerId::Player2) continue;

            int location = -1;
            if (std::get_if<BaseLocation>(&*unit.location)) {
                location = 0;
            } else if (const auto* at = std::get_if<BattlefieldLocation>(&*unit.location)) {
                for (int i = 0; i < num_battlefields; ++i)
                    if (state.battlefields[i].id == at->id) location = i + 1;
            }
            if (location < 0) continue;

            std::vector<float> row(num_cols, 0.0f);
            row[0] = unit.controller == observer ? 1.0f : 0.0f;
            row[1] = static_cast<float>(location);
            const bool visible = knowledge::identityVisible(state, object_id, observer);
            if (!visible) {
                row[4] = 1.0f;   // hidden: keep only who and where
            } else {
                row[2] = cardIdOrZero(unit.card_def_id);
                row[3] = unit.isToken() ? 1.0f : 0.0f;
                row[5] = static_cast<float>(unit.current_might);
                row[6] = static_cast<float>(unit.base_might);
                row[7] = static_cast<float>(unit.damage_marked);
                row[8] = static_cast<float>(unit.temp_might_bonus);
                row[9] = unit.is_exhausted ? 1.0f : 0.0f;
                row[10] = unit.is_stunned ? 1.0f : 0.0f;
                row[11] = unit.combat_designation == CombatDesignation::Attacker ? 1.0f
                        : unit.combat_designation == CombatDesignation::Defender ? 2.0f : 0.0f;
                row[12] = cardIdOrZero(attachedGear(state, unit));
                row[13] = static_cast<float>(unit.assault_value);
                row[14] = static_cast<float>(unit.shield_value);
                row[15] = static_cast<float>(unit.deflect_value);
                row[16] = static_cast<float>(unit.buff_count);
                row[17] = static_cast<float>(unit.temp_buff_count);
                row[18] = unit.hasKeyword(Keyword::Tank) ? 1.0f : 0.0f;
                row[19] = unit.hasKeyword(Keyword::Backline) ? 1.0f : 0.0f;
                row[20] = unit.hasKeyword(Keyword::Ganking) ? 1.0f : 0.0f;
            }
            rows.insert(rows.end(), row.begin(), row.end());
            ids.push_back(objectIdOrMinusOne(object_id));
        }

        const py::ssize_t n = static_cast<py::ssize_t>(ids.size());
        py::array_t<float> features({n, static_cast<py::ssize_t>(num_cols)});
        std::copy(rows.begin(), rows.end(), features.mutable_data());
        py::array_t<int64_t> object_ids(n);
        std::copy(ids.begin(), ids.end(), object_ids.mutable_data());
        return py::make_tuple(features, object_ids);
    }

    // For each legal action, the game objects it involves, as object ids
    // (-1 = none), shape (num_legal, 6):
    //   [source card or ability source, target 1, target 2,
    //    unit moved 1, unit moved 2, chosen object]
    // Match these against board_units()'s object_ids to find which unit row
    // an action points at. Objects that aren't board units (cards in hand,
    // spells on the chain, ...) simply won't match.
    py::array_t<int64_t> legal_action_objects() const {
        const int n = num_legal();
        py::array_t<int64_t> out({n, 6});
        if (n == 0) return out;
        int64_t* data = out.mutable_data();
        const auto& legal = engine().currentStep().legal;
        for (int i = 0; i < n; ++i) {
            const Intent& intent = legal[i];
            int64_t* row = data + static_cast<size_t>(i) * 6;
            row[0] = objectIdOrMinusOne(intent.card != kInvalidId ? intent.card : intent.ability_source);
            row[1] = intent.targets.size() > 0 ? objectIdOrMinusOne(intent.targets[0]) : -1;
            row[2] = intent.targets.size() > 1 ? objectIdOrMinusOne(intent.targets[1]) : -1;
            row[3] = intent.units_to_move.size() > 0 ? objectIdOrMinusOne(intent.units_to_move[0]) : -1;
            row[4] = intent.units_to_move.size() > 1 ? objectIdOrMinusOne(intent.units_to_move[1]) : -1;
            row[5] = intent.chosen_objects.size() > 0 ? objectIdOrMinusOne(intent.chosen_objects[0]) : -1;
        }
        return out;
    }

    // Our own featurization of every legal action (see actionRowColumns()):
    // (features float32 (num_legal, len(action_row_columns())),
    //  object ids int64 (num_legal, len(action_object_columns())), -1 = none).
    std::pair<py::array_t<float>, py::array_t<int64_t>> legal_action_rows() const {
        const auto columns = actionRowColumns();
        const int n = num_legal();
        const size_t num_columns = columns.size(), num_objects = kActionObjectColumns.size();
        py::array_t<float> features({static_cast<size_t>(n), num_columns});
        py::array_t<int64_t> objects({static_cast<size_t>(n), num_objects});
        if (n == 0) return {features, objects};
        std::fill_n(features.mutable_data(), static_cast<size_t>(n) * num_columns, 0.0f);
        std::fill_n(objects.mutable_data(), static_cast<size_t>(n) * num_objects, int64_t{-1});

        const StepResult& step = engine().currentStep();
        const GameState& state = engine().state();
        const PlayerId who = step.perspective;
        const PromptDescription prompt = describePrompt(state, step.prompt, step.legal, who, cards().db);
        std::vector<const OptionDescription*> option_of(static_cast<size_t>(n), nullptr);
        for (const auto& option : prompt.options)
            if (option.index < static_cast<size_t>(n)) option_of[option.index] = &option;
        const GameObjectId asking = prompt.source_card != kInvalidId ? step.prompt.source : kInvalidId;

        auto col = [&](const std::string& name) {
            return static_cast<size_t>(std::find(columns.begin(), columns.end(), name) - columns.begin());
        };
        const size_t type0 = col(columns[0]), prompt0 = kNumIntentTypes, role0 = col("role_action");
        const size_t value_col = col("value"), declines_col = col("declines"), place0 = col("place_base");
        const size_t zone0 = col("chosen_in_hand"), source0 = col("played_from_hand");

        for (int i = 0; i < n; ++i) {
            const Intent& intent = step.legal[static_cast<size_t>(i)];
            float* row = features.mutable_data() + static_cast<size_t>(i) * num_columns;
            int64_t* obj = objects.mutable_data() + static_cast<size_t>(i) * num_objects;
            auto first = [](const std::vector<GameObjectId>& v, size_t k) { return v.size() > k ? v[k] : GameObjectId{}; };

            row[type0 + static_cast<size_t>(intent.type)] = 1.0f;
            const int kind = static_cast<int>(prompt.kind);
            if (kind >= 0 && kind < kNumPromptKinds) row[prompt0 + static_cast<size_t>(kind)] = 1.0f;
            const OptionDescription* option = option_of[static_cast<size_t>(i)];
            row[role0 + (option ? static_cast<size_t>(option->role) : 0)] = 1.0f;
            row[value_col] = static_cast<float>(intent.chosen_value.value_or(-1));
            row[declines_col] = intent.declines ? 1.0f : 0.0f;
            row[col("ability_index")] = static_cast<float>(intent.ability_index);

            // Where the action puts something
            int place = placeOf(intent.play_location);
            if (place < 0) place = placeOf(intent.move_destination);
            if (place < 0 && intent.chosen_battlefield != kInvalidId && intent.chosen_battlefield.raw() < 4)
                place = static_cast<int>(intent.chosen_battlefield.raw()) + 1;
            if (place < 0 && prompt.kind == PromptKind::Location)
                place = placeFromLabel(state, intent.choice_label);
            if (place >= 0) row[place0 + static_cast<size_t>(place)] = 1.0f;

            const GameObjectId chosen = first(intent.chosen_objects, 0);
            row[col("card_id")] = visibleCard(state, intent.card, who);
            row[col("ability_source_id")] = visibleCard(state, intent.ability_source, who);
            row[col("target1_id")] = visibleCard(state, first(intent.targets, 0), who);
            row[col("target2_id")] = visibleCard(state, first(intent.targets, 1), who);
            row[col("moved_unit_id")] = visibleCard(state, first(intent.units_to_move, 0), who);
            row[col("chosen_object_id")] = visibleCard(state, chosen, who);
            row[col("named_card_id")] = cardIdOrZero(intent.chosen_card_def);
            row[col("mulligan1_id")] = visibleCard(state, first(intent.cards_to_mulligan, 0), who);
            row[col("mulligan2_id")] = visibleCard(state, first(intent.cards_to_mulligan, 1), who);
            row[col("asking_card_id")] = cardIdOrZero(prompt.source_card);
            // An ability another card grants (Forge, Gardens, ...): whose logic it is
            row[col("granted_ability_id")] = cardIdOrZero(intent.granted_ability_def);

            if (chosen != kInvalidId && state.objectExists(chosen)) {
                const GameObject& o = state.getObject(chosen);
                row[col("chosen_mine")] = o.controller == who ? 1.0f : 0.0f;
                row[col("chosen_exhausted")] = o.is_exhausted ? 1.0f : 0.0f;
                row[zone0 + static_cast<size_t>(zoneGroup(o.zone.get()))] = 1.0f;
            }
            row[col("alternative_cost")] = intent.use_alt_play_cost ? 1.0f : 0.0f;
            row[col("location_cost")] = intent.pay_location_cost ? 1.0f : 0.0f;
            if (intent.card != kInvalidId)
                row[source0 + static_cast<size_t>(intent.play_source)] = 1.0f;

            obj[0] = objectIdOrMinusOne(intent.card != kInvalidId ? intent.card : intent.ability_source);
            obj[1] = objectIdOrMinusOne(first(intent.targets, 0));
            obj[2] = objectIdOrMinusOne(first(intent.targets, 1));
            obj[3] = objectIdOrMinusOne(first(intent.units_to_move, 0));
            obj[4] = objectIdOrMinusOne(chosen);
            obj[5] = objectIdOrMinusOne(asking);
            obj[6] = objectIdOrMinusOne(first(intent.cards_to_mulligan, 0));
            obj[7] = objectIdOrMinusOne(first(intent.cards_to_mulligan, 1));
        }
        return {features, objects};
    }

    static std::vector<std::string> action_row_columns() { return actionRowColumns(); }
    static std::vector<std::string> action_object_columns() { return kActionObjectColumns; }

    // The asking code's words for each option ("Yes — ...", "Base", ...), for
    // debugging and for scripts/inspect_choices.py. observer: whose view the
    // words take (-1: the deciding player's). Cards the observer may not see
    // are only "card" (e.g. the other player's hand: what the browser page
    // may tell you about the agent's moves).
    std::vector<std::string> legal_action_labels(int observer = -1) const {
        const int n = num_legal();
        std::vector<std::string> labels(static_cast<size_t>(n));
        if (n == 0) return labels;
        const StepResult& step = engine().currentStep();
        const PlayerId viewer = observer < 0 ? step.perspective : fromIndex(observer);
        const PromptDescription d = describePrompt(engine().state(), step.prompt, step.legal,
                                                   viewer, cards().db);
        for (const auto& option : d.options)
            if (option.index < static_cast<size_t>(n))
                labels[option.index] = option.label.empty() ? option.text : option.label;
        return labels;
    }

    // The chain, for the browser page: one dict per item, the one resolving
    // now first, then top (resolves next) to bottom. Chain items are public
    // (CR 355), so nothing here is hidden from either player.
    //   source: its object id; name; controller: 0/1; is_spell; resolving;
    //   targets: the objects it chose (play-time targets and later picks);
    //   chosen_item_source: for "counter a spell", the object of the spell it
    //   chose, or -1.
    py::list chain_items() const {
        const GameState& state = engine().state();
        py::list out;
        auto sourceOfItem = [&](ChainItemId id) -> int64_t {
            for (const auto& item : state.chain.items)
                if (item.id == id) return objectIdOrMinusOne(item.source);
            return -1;
        };
        auto add = [&](const ChainItem& item, bool resolving) {
            py::dict d;
            d["source"] = objectIdOrMinusOne(item.source);
            d["name"] = state.objectExists(item.source) ? state.getObject(item.source).name.get()
                                                        : std::string("ability");
            d["controller"] = item.controller == PlayerId::Player1 ? 0 : 1;
            d["is_spell"] = item.is_spell;
            d["resolving"] = resolving;
            std::vector<int64_t> targets;
            for (const auto* list : {&item.targets, &item.chosen_objects})
                for (auto id : *list) {
                    const int64_t raw = objectIdOrMinusOne(id);
                    if (raw >= 0 && std::find(targets.begin(), targets.end(), raw) == targets.end())
                        targets.push_back(raw);
                }
            d["targets"] = targets;
            d["chosen_item_source"] =
                item.chosen_item != kInvalidId ? sourceOfItem(item.chosen_item) : int64_t{-1};
            out.append(d);
        };
        // The item resolving now may still be on the chain too: list it once.
        const auto& resuming = state.chain.resuming;
        bool resuming_listed = false;
        for (const auto& item : state.chain.items)
            if (resuming.has_value() && item.id == resuming->id) resuming_listed = true;
        if (resuming.has_value() && !resuming_listed) add(*resuming, true);
        for (auto item = state.chain.items.rbegin(); item != state.chain.items.rend(); ++item)
            add(*item, resuming.has_value() && item->id == resuming->id);
        return out;
    }

    // Whether `observer` may know which card an object is (a card in the other
    // player's hand or face down is not, unless revealed).
    bool identity_visible(int64_t object_id, int observer) const {
        const GameState& state = engine().state();
        const auto id = GameObjectId::fromRaw(static_cast<uint32_t>(object_id));
        return object_id >= 0 && state.objectExists(id) &&
               knowledge::identityVisible(state, id, fromIndex(observer));
    }

    // Face-down cards at battlefields, for the browser page: one dict each,
    //   id; battlefield: the battlefield's id; controller: 0/1;
    //   name: the card, or "" when `observer` may not know it.
    py::list hidden_cards(int observer) const {
        const GameState& state = engine().state();
        py::list out;
        for (const auto& bf : state.battlefields)
            for (auto card_id : bf.facedown) {
                if (!state.objectExists(card_id)) continue;
                const GameObject& card = state.getObject(card_id);
                py::dict d;
                d["id"] = objectIdOrMinusOne(card_id);
                d["battlefield"] = static_cast<int>(bf.id.raw());
                d["controller"] = card.controller == PlayerId::Player1 ? 0 : 1;
                d["name"] = knowledge::identityVisible(state, card_id, fromIndex(observer))
                                ? card.name.get() : std::string();
                out.append(d);
            }
        return out;
    }

    // Delayed abilities waiting to fire (CR 389), as seen by `player`:
    // float32[n, len(delayed_columns())]. Imperial Decree's "when any unit
    // takes damage this turn, kill it" is one. observation() only counts them,
    // so without this an agent can't tell which effect is waiting. They are
    // made by cards played face up, so both players know them.
    py::array_t<float> delayed_abilities(int player) const {
        const GameState& state = engine().state();
        const PlayerId me = fromIndex(player);
        const int turn = state.turn.turn_number;
        std::vector<const DelayedAbility*> waiting;
        for (const auto& da : state.delayed_abilities)
            if (!da.fired) waiting.push_back(&da);
        const py::ssize_t n = static_cast<py::ssize_t>(waiting.size());
        const py::ssize_t cols = static_cast<py::ssize_t>(kDelayedColumns.size());
        py::array_t<float> out({n, cols});
        auto r = out.mutable_unchecked<2>();
        for (py::ssize_t i = 0; i < n; ++i) {
            const DelayedAbility& da = *waiting[i];
            r(i, 0) = cardIdOrZero(da.card_def_id);
            r(i, 1) = da.controller == me ? 1.0f : 0.0f;
            r(i, 2) = da.watches() == me ? 1.0f : 0.0f;
            r(i, 3) = da.expiresAtEndOf(turn) ? 1.0f : 0.0f;
            r(i, 4) = da.expires_on_turn == DelayedAbility::kUntilFired ? 1.0f : 0.0f;
            r(i, 5) = da.repeats ? 1.0f : 0.0f;
            r(i, 6) = (da.subject != kInvalidId || da.target_filter != kInvalidId) ? 1.0f : 0.0f;
        }
        return out;
    }

    static std::vector<std::string> delayed_columns() { return kDelayedColumns; }

    // The standard move `player` is declaring (patches/alpharune/0002): while
    // the engine asks "move another unit with this move", nothing has moved
    // yet, so the board doesn't show it. → (place: 0 = base, 1..4 = battlefield
    // slot, -1 = no move in progress; object ids of the units in it so far,
    // matching board_units()'s).
    py::tuple move_in_progress(int player) const {
        const auto& move = engine().state().move_in_progress;
        std::vector<int64_t> units;
        if (move.units.empty() || move.player != fromIndex(player)) return py::make_tuple(-1, units);
        for (auto id : move.units) units.push_back(objectIdOrMinusOne(id));
        return py::make_tuple(placeOf(move.destination), units);
    }

    static std::vector<std::string> unit_columns() { return kUnitColumns; }

    // Human-readable description of each legal choice (for the demo and
    // for debugging), in the same order as the indices step() takes.
    std::vector<std::string> legal_action_strings() const {
        std::vector<std::string> out;
        if (done()) return out;
        for (const Intent& intent : engine().currentStep().legal)
            out.push_back(intent.describe());
        return out;
    }

    // Winner: 0 or 1, or -1 for a draw / no winner (including engine errors).
    int winner() const {
        if (!done()) return -1;
        return toIndex(engine().stepResult().winner);
    }

    // Current points of each player, [p0, p1].
    std::vector<int> scores() const {
        const GameState& s = engine().state();
        return {s.players[0].score, s.players[1].score};
    }

    // Why the game ended, e.g. "P1 reached 8 points" or "engine_error".
    std::string termination_reason() const {
        return done() ? engine().stepResult().termination_reason : "";
    }

    // Decisions applied so far in this game (to stop runaway games).
    int num_decisions() const { return decisions_; }

    int turn_number() const { return engine().state().turn.turn_number; }

    // The seed the current game actually uses (a random one if reset got 0).
    uint64_t seed() const { return seed_; }

    static int observation_size() { return ml::kStateFeatureDim; }
    static int action_feature_size() { return ml::kActionFeatureDim; }

private:
    const GameEngine& engine() const {
        if (!engine_) throw std::runtime_error("call reset() before using the Env");
        return *engine_;
    }

    // Deck lists are parsed once per path and reused.
    const DeckSubmission& deck(const std::string& path) {
        auto it = decks_.find(path);
        if (it == decks_.end())
            it = decks_.emplace(path, DeckValidator::loadFromDeckList(path, cards().db))
                     .first;
        return it->second;
    }

    struct Bot {
        std::unique_ptr<AgentInterface> agent;
        std::string spec;
        IsMctsAgent* ismcts = nullptr;       // set for ismcts (its search summary)
        ScriptedAgent* scripted = nullptr;   // set for scripted (it reports an index)
    };

    // Build an agent the way alpharune's buildAgent (src/main.cpp) does. The
    // search agents need the live game's deck paths and engine seed so that
    // their internal copy of the game is the same game.
    Bot makeBot(const std::string& spec, uint64_t seed) const {
        const AgentSpec s = parseSpec(spec);
        Bot bot;
        bot.spec = spec;
        if (s.kind == "random") {
            bot.agent = std::make_unique<RandomAgent>(seed);
        } else if (s.kind == "random-player") {
            bot.agent = std::make_unique<RandomPlayerAgent>(seed, s.pass);
        } else if (s.kind == "scripted") {
            auto a = std::make_unique<ScriptedAgent>(cards().db);
            bot.scripted = a.get();
            bot.agent = std::move(a);
        } else if (s.kind == "mcts") {
            bot.agent = std::make_unique<MctsAgent>(
                deck_paths_[0], deck_paths_[1], /*registry_path=*/"", seed_, seed,
                s.sims, MatchFormat::BestOf1);
        } else {  // ismcts
            auto a = std::make_unique<IsMctsAgent>(
                deck_paths_[0], deck_paths_[1], /*registry_path=*/"", seed_, seed,
                s.sims,
                s.perfect ? IsMctsAgent::WorldModel::Perfect
                          : IsMctsAgent::WorldModel::Sampled,
                MatchFormat::BestOf1);
            bot.ismcts = a.get();
            bot.agent = std::move(a);
        }
        return bot;
    }

    std::map<std::string, DeckSubmission> decks_;
    std::unique_ptr<EventBus> bus_;
    std::unique_ptr<GameEngine> engine_;
    std::array<std::string, 2> deck_paths_;
    std::array<Bot, 2> bots_;
    uint64_t seed_ = 0;
    int decisions_ = 0;
};

// ─── Python bindings ─────────────────────────────────────────────────────────

PYBIND11_MODULE(riftbound_py, m) {
    m.doc() = "Python bindings for the alpharune Riftbound engine";

    py::class_<Env>(m, "Env")
        .def(py::init<>())
        .def("reset", &Env::reset, py::call_guard<py::gil_scoped_release>(),
             py::arg("deck1_path"), py::arg("deck2_path"), py::arg("seed") = 0)
        .def("done", &Env::done)
        .def("current_player", &Env::current_player)
        .def("num_legal", &Env::num_legal)
        // (reset above, and) step and agent_choose let go of Python's global lock (the
        // GIL) while the C++ runs, so several games can play at once in
        // Python threads (e.g. ISMCTS searches on different CPU cores).
        // Safe because they touch no Python objects. Each Env must still be
        // used by only one thread at a time.
        .def("step", &Env::step, py::arg("index"), py::call_guard<py::gil_scoped_release>())
        .def("agent_choose", &Env::agent_choose, py::call_guard<py::gil_scoped_release>(), py::arg("spec"),
             py::arg("agent_seed") = 1)
        .def("seed", &Env::seed)
        .def("observation", &Env::observation, py::arg("player"))
        .def("legal_action_features", &Env::legal_action_features)
        .def("legal_action_strings", &Env::legal_action_strings)
        .def("board_units", &Env::board_units, py::arg("player"))
        .def("legal_action_objects", &Env::legal_action_objects)
        .def("legal_action_rows", &Env::legal_action_rows)
        .def_static("action_row_columns", &Env::action_row_columns)
        .def_static("action_object_columns", &Env::action_object_columns)
        .def("legal_action_labels", &Env::legal_action_labels, py::arg("observer") = -1)
        .def("identity_visible", &Env::identity_visible, py::arg("object_id"), py::arg("observer"))
        .def("hidden_cards", &Env::hidden_cards, py::arg("observer"))
        .def("chain_items", &Env::chain_items)
        .def_static("unit_columns", &Env::unit_columns)
        .def("delayed_abilities", &Env::delayed_abilities, py::arg("player"))
        .def_static("delayed_columns", &Env::delayed_columns)
        .def("move_in_progress", &Env::move_in_progress, py::arg("player"))
        .def("winner", &Env::winner)
        .def("scores", &Env::scores)
        .def("termination_reason", &Env::termination_reason)
        .def("num_decisions", &Env::num_decisions)
        .def("turn_number", &Env::turn_number)
        .def_static("observation_size", &Env::observation_size)
        .def_static("action_feature_size", &Env::action_feature_size);
}