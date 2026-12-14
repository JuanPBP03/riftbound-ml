# riftbound-ml

A reinforcement-learning agent (PPO) for the Riftbound trading card game, built on
the [alpharune](external/alpharune) C++ engine. Course project: do text embeddings of
card rules text let an agent transfer its strategy to unseen but functionally similar
cards, compared with learned card-ID embeddings?

## Setup (Ubuntu or WSL)

```bash
# 1. Clone, including the pinned alpharune engine
git clone --recursive <this repo's URL>
cd riftbound-ml

# 2. A Python environment (3.10+), e.g.
python -m venv .venv && source .venv/bin/activate

# 3. PyTorch – pick the build for your machine:
pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU
pip install torch --index-url https://download.pytorch.org/whl/cpu     # no GPU
#    (Older GPUs such as the GTX 10xx series need the cu126 build.)

# 4. Everything else: system packages, Python packages, build, check
./setup.sh
```

`setup.sh` asks for your password once (for `apt-get`); use `./setup.sh --no-apt` if
the system packages are already installed. The first build downloads OpenSpiel and
takes several minutes. It ends by running `scripts/check.py`, which should print `ALL OK`.
It also installs this repo's `rbml` package in editable mode (`pip install -e .`), so
the scripts can import it from any folder, and edits to `rbml/` take effect immediately.

Already cloned without `--recursive`? Run `git submodule update --init`.

### Google Colab

Open `colab.ipynb` in Colab (*File → Open notebook → GitHub*) and run the cells in order.
It clones the repo, runs `setup.sh --cache` with the build cached on your Google Drive
(the first session builds for ~15 minutes, later ones reuse it), and saves training runs
to Drive so they survive disconnects.

## Changes to alpharune

alpharune is used at a pinned commit and never edited directly. Our changes to it are
patch files in `patches/alpharune/`, which `setup.sh` applies before building:

| Patch | What it changes |
|---|---|
| `0001-combat-damage-step-by-step.patch` | combat damage is always split step by step ("which unit takes lethal damage next?") instead of as one list of every possible split |

To add one: edit the file inside `external/alpharune`, then
`git -C external/alpharune diff > patches/alpharune/000N-short-name.patch`.

## Training

Settings live in `rbml/config.py` (deck pools, opponent, model, PPO parameters). Edit
the defaults there, or override any of them on the command line with `--name value`:

```bash
python scripts/train.py
python scripts/train.py --representation tokens --opponent scripted --seed 2
python scripts/train.py --help                      # every setting
tensorboard --logdir runs        # then open http://localhost:6006
```

Each run gets a folder in `runs/` with its `config.json`, TensorBoard logs and
checkpoints (`model_<decisions>.pt`), plus `resume.pt` to continue an interrupted run
exactly where its last checkpoint left it (same learning-rate schedule, optimizer state
and log curve; use a small `--save_every` on Colab):

```bash
python scripts/train.py --resume runs/<run>/resume.pt [--num_workers N] [--device cuda]
```

Key settings:

| Setting | Meaning |
|---|---|
| `representation` | `flat` (MLP on alpharune's feature vector) or `tokens` (attention model) |
| `reward_file` | extra rewards on top of the game result: a TOML file with `[bonus]` terms (change the goal: teachers) and/or `[potential]` terms (shaping that keeps the goal); see `rbml/rewards.py` and `teachers/` |
| `auto_pay` | `true`: which rune pays each point of a cost is left to the engine (its first option, as the scripted agent picks), instead of being ~half of the agent's decisions. Off by default; keep it the same within a comparison |
| `moves_in_steps` | `true`: a move is two steps, "move to battlefield X" then which unit, the way targets already are; and when the engine asks "move another unit with this move?", each option shows the move's destination and the units already in it are marked `moving_now` (nothing has moved yet, so the board alone doesn't show it). Without it every unit-and-destination pair is its own option, so moving loses to End Turn under greedy play even when the agent prefers to move. Off by default; models trained without it keep seeing moves as before. Needs the rebuilt engine (patch 0002) |
| `lr_floor` | where the learning rate ends, as a fraction of `learning_rate` (falls linearly): 0 = down to ~0 (default), 0.2 = a fifth of it, 1 = constant |
| `delayed_tokens` | token mode: `true` adds the delayed abilities waiting to fire (Imperial Decree's "this turn", Deadly Flourish's "when it dies") as tokens: which card, whose, ends this turn, repeats. Without them the agent sees only a count. Off by default (older checkpoints have no input for them); needs the rebuilt wrapper (`cmake --build build_py --target riftbound_py`, or `./setup.sh`) |
| `card_embedding` | tokens model: `id` (a learned vector per card), `attributes` (computed from each card's type, domains, costs, might, keywords and effect terms like `[Stun]`; see `rbml/cards.py`) or `text` (the `attributes` table plus a frozen language-model embedding of each card's rules text, with icons spelled out and reminder text removed, so it differs from `attributes` only by the rules text (`TEXT_STYLE`, `TEXT_WITH_ATTRIBUTES` and `card_text_table` in `rbml/cards.py`); needs `sentence-transformers`, and downloads the model the first time; the table is cached in `.cache/`) |
| `attention_kernel` | `auto` or `math`: which GPU kernel computes attention (speed only; `math` can be much faster on older GPUs, compare with `profile_training.py`) |
| `value_sees_choice` | `true`: the value head also sees the options being chosen between, so a spell's target pick is judged against the value of having chosen that spell (default `false`; `--init_model` from a model without it works, its value starts out unchanged) |
| `upgo_coef` | weight of an extra UPGO policy-gradient term (AlphaStar's upgoing policy update) on top of PPO's: its return follows the actual play only while it went better than the value expected, otherwise it trusts the value. 0 = off (plain PPO, default); 0.1 is Zhao & Sugawara's (ICMLA 2024) best weight. Logs `losses/upgo_loss` and `diagnostics/upgo_*` |
| `learner_decks`, `opponent_decks` | deck pools, e.g. `"fiora"`, `"all,-zed"`, or paths to your own deck files |
| `opponent` | `random`, `scripted`, `mcts:sims=N`, `ismcts:sims=N`, `snapshot`, `snapshot:latest`, `self`, `model:<checkpoint>`, or a mix like `"3*scripted+mcts:sims=100"` (each game draws one) |
| `curriculum` | opponents that change during training, e.g. `"0: random; 15%: 3*scripted+snapshot; 50%: scripted+2*snapshot:latest+2*snapshot"` (replaces `opponent`) |
| `snapshot_every`, `snapshot_pool` | self-play: updates between frozen copies of the learner, and how many recent copies `snapshot` draws from |
| `snapshot_decks` | decks a snapshot opponent plays (default: `learner_decks`, so self-play is mirror matches) |
| `num_envs`, `num_steps`, `num_threads` | games played at once, steps per game per update, threads (use ~CPU cores for ISMCTS) |
| `device` | `auto`, `cpu` or `cuda` (the token model trains ~3× faster on a GPU) |
| `num_workers` | worker processes that play the games, so all cores are used (try the number of logical cores; 0 = everything in one process) |

### Curriculum and self-play

`model:<checkpoint>` is any saved model as a fixed opponent: a teacher, or a strong
earlier run. It plays with its own settings (its run's `config.json`), so an ID model
can face an attributes learner, and like snapshots it plays the learner's decks.

**Teachers.** A reward file (`--reward_file`) adds rewards on top of the game result.
`[bonus]` terms change what the agent optimizes, which is the point of a teacher: e.g.
`teachers/combat.toml` rewards winning combats. Train one from a good model, then put
it in the learner's opponent mix with `model:`. `[potential]` terms (e.g.
`teachers/point_shaping.toml`) are shaping that leaves the goal unchanged. Each run
copies its reward file into its folder, prints whether its objective changed, and logs
every term per game under `rewards/` in TensorBoard.

`self` is self-play on both seats: the network being trained plays both sides of a mirror
match (on `snapshot_decks`), and every decision of both seats is trained on, so each game
gives twice the data, and both sides' moves are batched on the GPU with the rest. Each
seat's advantages are computed from that seat's own decisions; the final result goes to
the last mover and its opposite to the other seat (`compute_advantages` in `ppo.py`,
checked by `tests/test_advantages.py`). On its own, pure self-play can cycle between
strategies that beat each other, so mix in frozen snapshots and built-in agents, e.g.
`--opponent "2*self+snapshot+scripted"`. TensorBoard's `games/win_rate` leaves `self`
games out (they're ~0.5 by design); `games/win_rate_vs/self` shows them. Note that
decision counts then include both seats' decisions: a run reaches its `total_steps`
in fewer games than with other opponents.

`snapshot` is an opponent like the built-in ones: a frozen copy of the learner. Every
`snapshot_every` updates the current network is saved to `runs/<run>/snapshots/`, and
each game against `snapshot` draws one of the newest `snapshot_pool` copies
(`snapshot:latest` always takes the newest). A snapshot plays the learner's own decks
(`snapshot_decks`), since those are the only ones it has learned. The first copy is the untrained network,
so self-play can start from the first update. Mixing in older copies and built-in agents
keeps the learner from forgetting how to beat strategies it no longer plays itself.

A `curriculum` switches the opponent mix at set points in training (games already
being played finish against their opponent):

```bash
python scripts/train.py --curriculum "0: random; 15%: 3*scripted+snapshot; 50%: scripted+ismcts:sims=30+2*snapshot:latest+2*snapshot"
```

TensorBoard shows the stage (`curriculum/stage`) and, whenever a mix is playing, the win
rate against each opponent (`games/win_rate_vs/snapshot` should hover near 0.5 when
self-play is working: the learner is playing itself). Every snapshot stays on disk, so
`scripts/evaluate.py` can play any two of them (copy the run's `config.json` next to them first).

## Other tools

| Command | What it does |
|---|---|
| `python scripts/check.py` | quick test of the environment, both models and a tiny training run |
| `python scripts/match_agents.py ismcts:sims=30 scripted --games 200 --threads 12` | strength of built-in agents against each other, with a 95% CI |
| `python scripts/evaluate.py runs/<run>/model_<n>.pt scripted --games 500` | any two players (checkpoints and/or built-in agents): win rate with a 95% CI, plus a CSV with one row per game in `evaluations/` |
| `python scripts/inspect_text_embeddings.py --card 312` | text card embedding: the sentence each card is described by, and the cards closest to it (to check the embedding, and to pick similar cards for substitution tests) |
| `python scripts/audit_targets.py runs/<run>/model_<n>.pt --games 200` | per card: how often the model aims an effect at its own units vs the opponent's (e.g. readying an enemy unit) |
| `python scripts/stress_test.py --models baseline_s1 text_s1 control_120m` | stress tests: puts the models in saved game situations (held-out decks: a Discipline / Punch First that decides a fight, a win that needs a card it never trained on; a lost position), each checked by playing every option out, with the right play stated and prints every model's probability for each legal option, side by side; `--list`, `--scenario <name>`, `--pause` between scenarios, `--find` to search new situations (see the script's docstring) |
| `python web/stress_view.py --models baseline_s1 text_s1 control_120m` | the same stress tests on the board in the browser (open the address it prints): each situation from the model's seat, every model's probabilities as bars beside it, and on each target card in a target question; ← → or the list to step through them (they are all loaded at the start, about half a minute) |
| `python scripts/profile_training.py --representation tokens --device cuda` | where training time goes |
| `python web/relay.py --model runs/<run>/model_<n>.pt` | play against a trained agent in the browser (open the address it prints): the board with card images; click a highlighted card for its actions, hover over an action to see the cards it uses; alpharune's text page is at `/classic` |
| `python web/relay.py --agent scripted` | the same, against a built-in agent |
| `python web/relay.py --model ... --explain` | also prints the agent's most likely options and their probabilities at each choice |
| `python web/sync_test.py` | checks the browser game and the Python copy stay identical |
| `python scripts/inspect_choices.py` | shows decisions as the agent sees them, and flags any where different choices look identical |
| `python tests/test_games.py` | checks that worker processes play exactly the same games as one process |
| `python tests/test_choices.py` | checks that splitting decisions into steps (card, then targets; with `--moves_in_steps`, destination then unit) keeps every action reachable |

## Layout

```
rbml/                    the library (imported as `rbml`)
  config.py              all settings
  env.py                 one game from the learner's side (opponent, decks, rewards)
  curriculum.py          the opponent schedule and the snapshot pool (self-play)
  cards.py               each card's attributes or text embedding from alpharune's card files (card_embedding=attributes / text)
  choices.py             splits each decision into steps: which action, then its targets (or, with moves_in_steps, which unit moves)
  observation*.py        game state → model input (flat vector or tokens)
  model*.py              the two models: FlatMLP and TokenAttention
  buffer.py, ppo.py      rollout storage and the PPO update
scripts/                 train.py (the training loop), check, match_agents, profile_training
web/                     relay.py (play in the browser), board.html (its page), sync_test.py
tests/                   engine wrapper tests
native/                  C++ wrapper: alpharune → Python module riftbound_py (pybind11)
external/alpharune/      the engine (git submodule, pinned commit)
decks/                   your own deck files (e.g. for substitution tests)
scenarios/               saved game situations for scripts/stress_test.py
runs/                    training output (not in git)
```