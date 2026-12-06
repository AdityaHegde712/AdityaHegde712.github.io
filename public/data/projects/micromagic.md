# MicroMagic: Imperfect-Information Tensorized Magic: The Gathering Micro-Environment, Determinized AlphaZero-Lite MCTS, Distributed Ray Self-Play, and Statistical Tournament Suite

**Repository:** https://github.com/maxogarcia/MicroMagic.git

---

## 1. Executive Summary & Problem Framing

### 1.1 The Imperfect-Information Strategy Game Gap in RL Benchmarks
Standard reinforcement learning benchmarks predominantly evaluate either continuous control (MuJoCo, Gymnasium Classic Control) or two-player perfect-information board games (Chess, Go, Shogi). Trading Card Games (TCGs) such as *Magic: The Gathering* (MTG) introduce a fundamentally distinct combination of algorithmic challenges that are poorly captured by standard environments:
1. **Imperfect Information & Hidden State**: Players observe their own hand and the shared battlefield, but cannot observe the opponent's hand or the ordering of either player's remaining library. Standard MCTS over the true `GameState` would leak hidden information; search algorithms must instead operate over belief-consistent determinizations.
2. **Non-Alternating Turn & Priority Structure**: Unlike turn-based board games where players strictly alternate `0 -> 1 -> 0`, MTG combat interrupts the active player's turn: after `DECLARE_ATTACKERS`, control shifts mid-turn to the defending player (`1 - active`) during `DECLARE_BLOCKERS`, before returning to the active player for `MAIN2`.
3. **Dynamic Legal-Action Masking & Multi-Step Spell Resolution**: A single turn mixes land drops, creature casting, untargeted spells, two-step targeted spells (`PLAY_HAND` -> `CHOOSE_TARGET`), attacker declarations, and per-blocker assignments. Out of `29` discrete actions, typically only 1–8 are legal at any decision point, and ~25% of decisions are forced moves (`legal.size == 1`).
4. **Severe Deck & First-Player Asymmetry**: Under uniform random play across 1,000 diagnostic games (`results/tabular/bias_random_v_random.csv`), the `midrange` deck defeats `aggro` 83.4% of the time (95% Wilson CI: `[0.783, 0.875]`), and moving first (`seat 0`) confers a substantial advantage (`53.6%` vs `36.0%` in `aggro_vs_aggro`). Naive single-seat or single-deck evaluation conflates agent skill with seat/deck bias.

### 1.2 Core Engineering Hypothesis & System Objectives
`MicroMagic` resolves these challenges by providing a self-contained, high-throughput, Python-native MTG micro-environment and multi-paradigm RL experimentation suite (`src/micromagic/`). The framework is engineered around four core invariants:
- **Frozen Tensorized Contract (`spec.py`)**: A 925-dimensional `float32` observation vector scaled to `[0, 1]` and a 29-action discrete space with exact boolean legality masks (`GameState.legal_actions()`), shared identically across baselines, tabular RL, SB3 `MaskablePPO`/`MaskableDQN`, determinized MCTS, AlphaZero-lite, and the interactive browser play server.
- **Zero-Leakage Information Isolation**: `GameState.observe(player)` exposes only public zones and `player`'s own hand; `GameState.determinize(player, rng)` sorts and resamples the opponent's hand + remaining library and the acting player's remaining library so search trees never depend on true hidden card order.
- **Balanced 4-Matchup Evaluation Protocol**: Training and evaluation rotate learners across all `(deck, seat)` combinations (`aggro` vs `midrange` and `midrange` vs `aggro`, alternating `seat 0` / `seat 1`), reporting 95% Wilson score confidence intervals and Bradley–Terry Maximum Likelihood Elo ratings with non-parametric bootstrap CIs.
- **Multi-Paradigm Algorithmic Coverage**: Native implementations spanning rule-based heuristics (`HeuristicAgent`), state-abstracted tabular RL (`MonteCarloAgent`, `SarsaAgent`), masked deep RL (`MaskablePPOAgent`, `MaskableDQNAgent`), PIMC + PUCT search (`MCTSAgent`, `AlphaZeroAgent`, `PolicyNetAgent`), and potential-based reward shaping (`ShapedRewardWrapper`).

### 1.3 Runtime Topology & Target Workloads
- **Primary Environment**: Python `>=3.10` (CI matrix tested on Python 3.10, 3.11, 3.12, 3.13 on `ubuntu-latest`), NumPy `>=1.26.0`, SciPy `>=1.12.0`, Pandas `>=2.2.0`, Gymnasium `>=0.29`, PettingZoo `>=1.24`.
- **Optional `[rl]` Stack**: PyTorch `>=2.2` (CPU wheels in CI), `stable-baselines3>=2.3`, `sb3-contrib>=2.3`, `pyyaml>=6.0`, `ray>=2.10.0`, `matplotlib>=3.8.0`.
- **Execution Modes**:
  - *Single-Core Engine & Search*: `GameState` (`__slots__`, flat NumPy lookup arrays) achieving `5,320.1` agent-loop steps/sec on a single pinned core (`i7-10750H`).
  - *Vectorized Deep RL Training*: `DummyVecEnv`, `SubprocVecEnv` (`spawn`), and `RayVecEnv` (`RayEnvWorker` actors) for `MaskablePPO` and `MaskableDQN` against a dynamic `OpponentPool`.
  - *Distributed AlphaZero-Lite Self-Play*: `ProcessPoolExecutor` or `RaySelfPlayPool` (`RaySelfPlayWorker` actors with `torch.set_num_threads(1)`).
  - *Interactive Play & Replay Server*: Standard-library `ThreadingHTTPServer` (`python -m micromagic.play`) serving a browser UI for Human vs Bot, Bot vs Bot, and LAN Human vs Human play, plus standalone HTML game replays.

---

## 2. Architecture & Technical Stack

### 2.1 System Architecture Diagram

```text
+-----------------------------------------------------------------------------------+
|                        ENVIRONMENT & RULES ENGINE LAYER                           |
|  src/micromagic/env/                                                              |
|  +-----------+    +---------------+    +-------------------+    +--------------+  |
|  | spec.py   |--->| cards.py      |--->| state.py          |--->| rewards.py   |  |
|  | 29 actions|    | 25 cards      |    | GameState         |    | ShapedReward |  |
|  | 925 obs   |    | Flat lookups  |    | clone/determinize |    | Wrapper      |  |
|  +-----------+    +---------------+    +-------------------+    +--------------+  |
|                                           |             |                         |
|                          +----------------+             +----------------+        |
|                          v                                               v        |
|                 +------------------+                           +---------------+  |
|                 | gym_env.py       |                           | aec.py        |  |
|                 | MicroMagicGymEnv |                           | MicroMagicAEC |  |
|                 +------------------+                           +---------------+  |
+--------------------------|-----------------------------------------------|--------+
                           |                                               |
         +-----------------+-----------------+                             |
         v                                   v                             v
+-----------------------------+   +-----------------------+   +---------------------+
| DEEP RL & TRAINING LAYER    |   | SEARCH & ALPHAZERO    |   | TABULAR & ABSTRACTION|
| src/micromagic/training/    |   | src/micromagic/search/|   | src/micromagic/     |
| - common.py (OpponentPool)  |   | - mcts.py (PIMC+PUCT) |   | - tabular/          |
| - parallel.py (Subproc/Ray) |   | - evaluators.py       |   |   abstraction (19.2k) |
| - train_ppo.py              |   |   (Rollout/Heuristic) |   |   macros (9 actions)|
| - train_dqn.py              |   | - agents/alphazero.py |   | - abstraction/      |
| - train_alphazero.py        |   |   PolicyValueNet      |   |   features (11.52k) |
| - parallel_alphazero.py     |   |   AlphaZeroAgent      |   |   macros (MacroAgent|
+-----------------------------+   +-----------------------+   +---------------------+
         |                                   |                             |
         +-----------------------------------+-----------------------------+
                                             |
                                             v
+-----------------------------------------------------------------------------------+
|                  TOURNAMENT, EVALUATION & INTERACTIVE PLAY LAYER                  |
|  src/micromagic/tournaments/          src/micromagic/evaluation/                  |
|  - runner.py (TournamentRunner)       - elo.py (Bradley-Terry MLE + Bootstrap CI) |
|  - launcher.py (YAML -> Round-Robin)  - wilson.py (95% Wilson Score Intervals)    |
|  - protocols.py (Agent/GameState)     - matrix.py (Head-to-Head / Pairwise CSV)   |
|                                                                                   |
|  src/micromagic/play/ (Stdlib ThreadingHTTPServer, JSON REST API, play.html)      |
+-----------------------------------------------------------------------------------+
```

### 2.2 Repository Directory Layout

```text
MicroMagic/
├── .github/workflows/ci.yml        # GitHub Actions: Python 3.10-3.13, CPU torch, pytest
├── pyproject.toml                  # Package metadata, core deps, [test,rl] extras
├── configs/                        # 10 YAML experiment & benchmark configs
│   ├── alphazero_full.yaml         # 1M env steps, 16 workers, 2x32 self-play / 4x64 eval
│   ├── alphazero_smoke.yaml        # Fast end-to-end AlphaZero-lite verification
│   ├── ppo_full.yaml / ppo_stub.yaml
│   ├── dqn_full.yaml
│   ├── benchmark_env.yaml / benchmark_rollouts.yaml / benchmark_alphazero.yaml
│   ├── mcts_vs_random.yaml
│   └── tournament.yaml             # Round-robin config (random, heuristic, mc, sarsa, mcts)
├── docs/                           # Architecture & team design docs (interface.md, play.md, etc.)
├── results/                        # Persisted empirical CSVs, JSONs, and 300-DPI PNG figures
│   ├── benchmarks/                 # env_speed_*.json, benchmark_rollouts.*, alphazero_scaling.*, reward_ablation.csv
│   ├── figures/                    # learning_curves.png, reward_ablation.png, scaling_comparison.png, etc.
│   ├── mcts/                       # mcts_vs_random_2026-11-08.{csv,json}
│   ├── tabular/                    # mc_*, sarsa_*, bias_random_v_random.csv, bias_heuristic_v_heuristic.csv
│   └── tournament/                 # matches.csv, elo_ratings.csv, win_rates.csv, head_to_head.csv
├── runs/                           # Saved tabular training runs (mc_v_random, sarsa_v_random)
├── scripts/                        # 11 CLI runners (run_tournament.py, benchmark_*.py, plot_*.py, fuzz_masks.py)
├── src/micromagic/
│   ├── abstraction/                # 11,520-state Context abstraction & MacroAgent (GameState-level)
│   ├── agents/                     # Agent ABC, Random, Heuristic, PPO, DQN, Tabular, AlphaZero
│   ├── data/                       # cards.json (25 cards, 2 decks), play.html, replay_viewer.html
│   ├── env/                        # spec.py, cards.py, state.py, gym_env.py, aec.py, rewards.py, benchmark.py, replay.py
│   ├── evaluation/                 # elo.py, wilson.py, matrix.py, logging.py
│   ├── play/                       # __main__.py, server.py, session.py, bots.py
│   ├── search/                     # mcts.py (PIMC + PUCT), evaluators.py
│   ├── tabular/                    # 19,200-state Phase abstraction & (obs, mask) macro executor
│   ├── tournaments/                # runner.py, launcher.py, protocols.py
│   └── training/                   # common.py, parallel.py, parallel_alphazero.py, train_{ppo,dqn,alphazero,tabular}.py
└── tests/
    ├── spec/                       # 26 unit/spec test modules
    └── integration/                # 6 end-to-end integration test modules
```

### 2.3 Dependencies & Build Configuration (`pyproject.toml`)
- **Core Runtime Dependencies**: `numpy>=1.26.0`, `scipy>=1.12.0`, `pandas>=2.2.0`, `gymnasium>=0.29`, `pettingzoo>=1.24`. Note that `GameState`, `HeuristicAgent`, `MCTSAgent`, `TabularAgent`, `TournamentRunner`, and `micromagic.play` all run with zero PyTorch/SB3/Ray dependencies.
- **Test Extra (`[test]`)**: `pytest>=8.0.0`.
- **RL Extra (`[rl]`)**: `torch>=2.2`, `stable-baselines3>=2.3`, `sb3-contrib>=2.3`, `pyyaml>=6.0`, `ray>=2.10.0`, `matplotlib>=3.8.0`.
- **Protected Optional Imports**: Both `src/micromagic/training/parallel.py` and `src/micromagic/training/parallel_alphazero.py` guard `import ray` in `try/except (ImportError, ModuleNotFoundError)` blocks with `HAS_RAY` flags and `_DummyRay*` fallbacks, while `parallel.py` uses `os`, `platform`, `sys`, `multiprocessing` via `get_system_specs()` without requiring `psutil`.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Core Game Loop & Turn/Phase State Machine
Every game in `MicroMagic` is driven by `GameState(seed, decks, first_player=0)`:
1. **Initialization**: Shuffles both 30-card decks (`aggro` and `midrange` by default) into `library[0]` and `library[1]` without shrinking arrays (using `library_top` cursors). Draws `OPENING_HAND = 7` cards per player, then calls `_begin_turn(first_player, skip_draw=True)` so seat 0 skips its turn-1 draw.
2. **Phase Transitions**:
   `MAIN1` -> (`PASS` with eligible attackers) -> `DECLARE_ATTACKERS` -> (`PASS` with >=1 attacker) -> `DECLARE_BLOCKERS` (control switches to `1 - active`) -> (`_resolve_combat`) -> `MAIN2` -> (`PASS`) -> `_end_turn()` (clears damage/pump/deathtouch, switches `active = 1 - active`, increments `turn`).
   - If no creature can attack at `MAIN1 -> PASS`, or no attackers are declared at `DECLARE_ATTACKERS -> PASS`, `DECLARE_BLOCKERS` is skipped and the game transitions directly to `MAIN2`.
   - Casting a targeted spell in `MAIN1` or `MAIN2` saves `return_phase = self.phase`, sets `pending_card = card_id`, and transitions to `Phase.CHOOSE_TARGET`; resolving the target restores `self.phase = self.return_phase`.
3. **Termination & Truncation**:
   - **Win/Loss (`_terminal=True, _truncated=False`)**: Life reaches `<= 0` after spell resolution or combat damage (`_check_life_totals`), or a player attempts to draw from an empty library (`_draw` ends game with `winner = 1 - player`). Simultaneous `life <= 0` results in a draw (`winner = None`).
   - **Turn-Cap Draw (`_terminal=True, _truncated=True, _winner=None`)**: Triggered when `self.turn > MAX_TURNS` (`50`).

### 3.2 Agent Decision & Training Pipelines
- **SB3 Vectorized Deep RL (`train_ppo.py`, `train_dqn.py`)**:
  `YAML config` -> `OpponentPool(weights={"random": 0.1, "heuristic": 0.2, "self": 0.7})` -> `make_parallel_vec_env(n_envs, pool, seed, backend)` wrapping `Monitor(MatchupWrapper(MicroMagicGymEnv()))` -> `MaskablePPO` / `MaskableDQN` (`MlpPolicy`, `net_arch=[256, 256]`) -> `SnapshotCallback` (every 50,000 steps, max 10 frozen `PolicyAgent` snapshots) & `LearningCurveCallback` -> `model.save(out / "model.zip")` -> `common.evaluate()` across 500 games per opponent -> `eval_summary.csv` & `eval_by_deck_seat.csv`.
- **AlphaZero-Lite Self-Play (`train_alphazero.py`, `parallel_alphazero.py`)**:
  `PolicyValueNet(hidden=[256, 256])` -> `selfplay()` via `ProcessPoolExecutor` or `RaySelfPlayPool` (`play_selfplay_game`) -> skips forced moves (`legal.size == 1`), runs `AlphaZeroAgent.policy()` (`determinizations=2, simulations=32, dirichlet_alpha=0.3`), samples action for first `temperature_moves=10` decisions then argmax -> assigns terminal outcome `z in {-1, 0, +1}` from acting seat's view -> `ReplayBuffer(capacity=100,000)` -> `train_steps=200` Adam updates (`lr=1e-3, weight_decay=1e-4, batch_size=256`, grad norm clipped to `1.0`) optimizing `az_loss = CE(pi, logits) + MSE(z, value)` -> periodic `record_curve()` (both `AlphaZeroAgent` and search-free `PolicyNetAgent`) and `ckpt_iter<N>.pt`.
- **Unified Tournament Pipeline (`scripts/run_tournament.py` -> `tournaments/launcher.py`)**:
  `YAML config` -> `load_agent()` registry (`random`, `heuristic`, `tabular_mc`, `tabular_sarsa`, `mcts`, `alphazero`, `ppo`, `dqn`) -> `itertools.combinations(agents, 2)` -> `TournamentRunner.run_match()` with `swap_seats=True` and `(seed // 2) % len(deck_pairs)` -> `compute_agent_win_rates()` (95% Wilson CIs), `compute_head_to_head()`, `compute_pairwise_table()`, `fit_elo_with_bootstrap(num_bootstraps=1000)` -> outputs `matches.csv`, `win_rates.csv`, `head_to_head.csv`, `pairwise.csv`, `elo_ratings.csv` (and `final_*` aliases).

### 3.3 Interactive Play Server & Standalone Replay Pipeline
- **Browser Play Server (`src/micromagic/play/server.py`, `session.py`, `bots.py`)**:
  - `python -m micromagic.play` launches a stdlib `ThreadingHTTPServer` (default `127.0.0.1:8765`, or `--lan` for network play) backed by a thread-safe `GameStore` (`MAX_GAMES = 200`, `MAX_BODY = 64 KB`).
  - **REST API**: `GET /api/options` (available bots, decks, card catalog), `POST /api/games` (creates `GameSession` with per-human cryptographic `secrets` tokens), `GET /api/games/<id>?seat=&token=&reveal=` (returns `GameSession.view()`, redacting opponent hands unless `reveal_allowed()` holds), `POST /api/games/<id>/act` (validates human token and legal-action mask), `POST /api/games/<id>/bot_step` (advances one bot action for UI animation), and `GET /api/games/<id>/replay`.
  - **Bot Discovery (`bots.py`)**: Always exposes `random`, `heuristic`, `mcts` (`4x64`), `mcts_quick` (`2x24`); dynamically surfaces `runs/{ppo,dqn}/<run>/model.zip` (when `sb3_contrib` is installed) and `results/tabular/{mc,sarsa}_final.npz`.
- **HTML Replay Engine (`src/micromagic/env/replay.py`)**:
  - `GameRecorder` captures per-action board `snapshot()` dicts, plain-English `describe_action()` strings, `_why_no_blocks()` explanations, and `_events()` diffs (life deltas, creature deaths, draws, turn transitions), injecting JSON into `data/replay_viewer.html` (`/*__REPLAY_DATA__*/null`).

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Game Engine & Rules Simplifications (`src/micromagic/env/state.py`, `cards.py`)
`GameState` uses `__slots__` and pre-allocated NumPy arrays (`hand`, `creature`, `damage`, `tapped`, `sick`, `attacking`, `blocking`, `pump`, `deathtouched`, `blocker_queue`) paired with flat module-level NumPy lookup tables in `cards.py` (`COST`, `POWER`, `TOUGHNESS`, `TYPE`, `AMOUNT`, `TARGET`, `TEMPLATE`, `HAS_KEYWORD`) to eliminate Python object attribute lookups on the hot path.

Deliberate rules simplifications versus full MTG:
- **Sorcery-speed only**: No instants, no stack, no priority responses.
- **Generic mana**: Every untapped land pays `1` generic mana toward any cost.
- **Single-blocker combat**: At most one blocker per attacker; no damage-assignment ordering; no first strike (combat damage is simultaneous).
- **No mulligans**: Seat 0 skips its turn-1 draw; hand size is capped at `HAND_SIZE = 7` (drawing at 7 skips the draw).
- **25-Card Pool & 2 Preconstructed 30-Card Decks (`data/cards.json`)**:
  - `aggro`: 12 Mountain, 3 Raging Goblin, 2 Suntail Hawk, 3 Goblin Piker, 1 Wind Drake, 1 Gray Ogre, 2 Hill Giant, 1 Charging Monstrosaur, 2 Shock, 1 Volcanic Hammer, 1 Lava Axe, 1 Giant Growth.
  - `midrange`: 13 Forest, 1 Typhoid Rats, 1 Healer's Hawk, 2 Grizzly Bears, 2 Deadly Recluse, 1 Child of Night, 2 Trained Armodon, 2 Giant Spider, 2 Eviscerate, 1 Divination, 1 Serra Angel, 1 Natural Spring, 1 Colossal Dreadmaw.
  - **8 Keywords (`Keyword` IntEnum)**: `FLYING`, `REACH`, `HASTE`, `TRAMPLE`, `VIGILANCE`, `DEATHTOUCH`, `LIFELINK`, `CANT_BLOCK`.
  - **5 Spell Templates (`SpellTemplate` IntEnum)**: `BURN` (Shock, Volcanic Hammer, Lava Axe), `DESTROY` (Eviscerate), `PUMP` (Giant Growth), `DRAW` (Divination), `GAIN_LIFE` (Natural Spring).
- **Combat & Blocker Queue Mechanics (`_finish_declaring_attackers`, `_seek_next_blocker`, `_resolve_combat`)**:
  - Attackers without `VIGILANCE` tap upon finishing attacker declaration. Eligible defenders (non-empty, untapped, without `CANT_BLOCK`) populate `blocker_queue`; `_seek_next_blocker()` skips blockers with zero legal blocks (e.g., ground creatures when all attackers have `FLYING`).
  - Simultaneous combat damage in `_resolve_combat()`: unblocked attackers deal `max(power, 0)` to `life[opp]`; blocked attackers with `TRAMPLE` assign `min(power, max(lethal, 0))` to the blocker (where `lethal = min(1, remaining)` if `DEATHTOUCH` else `toughness - damage`) and spill excess to `life[opp]`; `LIFELINK` heals the controller for `max(power, 0)` on both attackers and blockers; `_destroy_lethally_damaged()` clears slots where `damage >= toughness` or `deathtouched == True`.
- **Gymnasium & PettingZoo Wrappers (`gym_env.py`, `aec.py`)**:
  - `MicroMagicGymEnv` wraps `GameState` for single-seat RL, auto-advancing the opponent via `_play_opponent()` (supporting both `(obs, mask)` policies and `act_from_state` search agents). Exposes `action_masks()` for `sb3-contrib` and `on_illegal="raise" | "pass"`.
  - `MicroMagicAECEnv` (`micromagic_v0`) implements PettingZoo's `AECEnv` with `Dict({"observation": Box(925,), "action_mask": Box(29,)})` observations, dynamically updating `agent_selection` to `possible_agents[state.current_player()]` so `DECLARE_BLOCKERS` mid-turn priority shifts work natively.

### 4.2 Tensorized Observation & Action Spaces (`src/micromagic/env/spec.py`)
All spaces are ego-centric ("my" = acting/observing player, "opp" = `1 - player`):
- **Action Space (`NUM_ACTIONS = 29`)**:
  - `0`: `PASS` (end phase / done attacking / decline block / end turn)
  - `1..7`: `PLAY_HAND` (hand slots `0..6`; hand is kept contiguous left-aligned on removal)
  - `8..12`: `ATTACK` (declare my creature slot `0..4` as attacker)
  - `13..17`: `BLOCK` (current blocker in `blocker_queue[blocker_cursor]` blocks opp creature slot `0..4`)
  - `18`: `TARGET_OPPONENT`
  - `19..23`: `TARGET_OPP_CREATURE` (opp slots `0..4`)
  - `24..28`: `TARGET_MY_CREATURE` (my slots `0..4`)
- **Observation Space (`OBS_DIM = 925`, `float32` clipped to `[0, 1]`)**:
  - `OBS_GLOBAL` (`18` dims): `my_life / 20`, `opp_life / 20`, `turn / 50`, 5-dim one-hot `Phase`, `is_my_turn`, `my_lands_total / 30`, `my_lands_untapped / 30`, `land_played_this_turn`, `opp_lands_total / 30`, `opp_lands_untapped / 30`, `my_hand_count / 7`, `opp_hand_count / 7`, `my_library_count / 30`, `opp_library_count / 30`.
  - `OBS_PENDING_SPELL` (`45` dims = `CARD_FEATURES`): Per-card vector (`25` one-hot id + `cost/10`, `power/10`, `toughness/10`, `is_land`, `is_creature`, `is_spell` + `8` keyword flags + `5` spell-template one-hot + `amount/10`). All zeros outside `CHOOSE_TARGET`.
  - `OBS_HAND` (`7 * 46 = 322` dims): `7` slots × (`1` presence flag + `45` `CARD_FEATURES`). Only the observer's own hand is populated.
  - `OBS_MY_CREATURES` & `OBS_OPP_CREATURES` (`2 * 5 * 54 = 540` dims): `5` slots per player × (`1` presence flag + `45` `CARD_FEATURES` + `8` status dims: `damage/10`, `tapped`, `summoning_sick`, `attacking`, `blocking`, `blocked`, `current_power/10`, `current_toughness/10`).
  - Total: `18 + 45 + 322 + 540 = 925`.

### 4.3 Determinized PIMC + PUCT MCTS & Evaluators (`src/micromagic/search/`)
To prevent information leakage in imperfect-information search, `MCTSAgent` implements **Ensemble Determinization** (Perfect-Information Monte Carlo, PIMC):
1. At each non-forced decision (`legal.size > 1`), `MCTSAgent.policy(state, player)` samples `K` determinized worlds (`determinizations`, default `4`) via `state.determinize(player, rng)`.
2. `GameState.determinize()` clones the state, concatenates and sorts `opp_hand` + `opp_remaining_library` before permuting (ensuring the determinization distribution is invariant to true hidden card positions), and sorts + permutes `my_remaining_library`.
3. Within each determinized world, `MCTS.search()` executes `simulations` (default `64`) PUCT iterations:
   $$a^* = \arg\max_a \left[ Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{\sum_b N(s, b) + 1}}{1 + N(s, a)} \right]$$
   where $Q(s, a) = W(s, a) / N(s, a)$ (0 if unvisited) and $c_{\text{puct}} = 1.5$.
4. **Non-Alternating Backup**: Because `DECLARE_BLOCKERS` flips control to `1 - active`, every `Node` stores `node.player = state.current_player()`. During backup along `path`, each `(parent, i)` adds `+value` if `parent.player == perspective` else `-value`.
5. **Evaluators (`evaluators.py`)**:
   - `HeuristicEvaluator`: Uniform legal priors + `board_value(state, player)` = `0.6 * tanh(1.5 * life_diff + 1.0 * board_diff + 0.3 * hand_diff + 0.2 * land_diff)`. Capping non-terminal values at `BOARD_VALUE_CAP = 0.6` prevents search from preferring a "good-looking" non-terminal state over an immediate `+1.0` win.
   - `RolloutEvaluator(depth=10)`: Uniform legal priors + random playout truncated at `depth` actions, scored by `board_value()`.
   - `NetworkEvaluator` (`agents/alphazero.py`): Calls `PolicyValueNet.predict(state.observe(player), state.legal_actions())`.

### 4.4 Neural Architectures & Masking (`agents/ppo.py`, `dqn.py`, `alphazero.py`)
- **`MaskablePPOAgent`**: Wraps `sb3_contrib.MaskablePPO` (`MlpPolicy`, `net_arch=[256, 256]`, `n_steps=256`, `batch_size=256`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.01`, `lr=3e-4`).
- **`MaskableDQNAgent` / `MaskableDQN`**: Patches SB3 `DQN` in three places because SB3 DQN lacks native action masking:
  1. `_sample_action` & `predict`: Samples epsilon-greedy and warm-up (`learning_starts=10,000`) actions strictly from `np.flatnonzero(masks[i])`.
  2. `MaskableDQNPolicy.predict`: Masks illegal Q-values to `-inf` (`q_values.masked_fill(~masks, -th.inf)`) before `argmax`.
  3. `MaskableReplayBuffer` + `train`: Stores `next_masks` of shape `(buffer_size, n_envs, 29)` from `info["action_mask"]`. During `train()`, `next_q_values` is masked with `next_masks` before `.max(dim=1)`; terminal states where all `next_masks` are `False` produce `-inf`, which is replaced with `0.0` via `th.where(th.isinf(next_q_values), 0.0, next_q_values)`.
- **`PolicyValueNet` (AlphaZero-lite)**:
  - Shared MLP trunk: `Linear(925, 256) -> ReLU -> Linear(256, 256) -> ReLU` (configurable via `hidden`).
  - Policy head: `Linear(256, 29)` logits; illegal logits set to `-inf` before softmax in `predict()` and `masked_log_softmax()`.
  - Value head: `Linear(256, 64) -> ReLU -> Linear(64, 1) -> Tanh` outputting scalar in `[-1, 1]`.
  - Loss (`az_loss`): `-(pis * masked_log_softmax(logits, masks)).sum(dim=-1).mean() + mean((values - zs)**2)` with `weight_decay=1e-4` in Adam.

### 4.5 State Abstraction & Tabular RL (`tabular/`, `abstraction/`, `agents/tabular.py`)
The repository contains two distinct macro-action abstractions developed across milestones:
1. **`src/micromagic/tabular/` (used by `MonteCarloAgent` & `SarsaAgent`)**:
   - **State Space (`NUM_STATES = 19,200`)**: 7 discrete buckets `(own_life: 4, opp_life: 4, power_diff: 5, my_creatures: 4, opp_creatures: 4, hand: 3, phase: 5)`.
   - **Macro Actions (`MacroAction`, 9 actions)**: `PLAY_LAND`, `CAST_BEST_CREATURE`, `BURN_FACE`, `BURN_BEST_CREATURE`, `ATTACK_ALL`, `ATTACK_SAFE`, `NO_ATTACK`, `BLOCK_VALUE`, `NO_BLOCK`. Operates purely on `(obs, primitive_mask)` via `compute_macro_mask()` and `execute_macro()`.
   - **Algorithms (`agents/tabular.py`)**: `MonteCarloAgent` (First-Visit MC Control with incremental running average `Q[s,a] += (G - Q[s,a]) / N[s,a]`) and `SarsaAgent` (on-policy `n_steps=4` SARSA with `alpha=0.1, gamma=0.99`). Checkpoints saved as compressed `.npz`.
2. **`src/micromagic/abstraction/` (`MacroAgent` & `scripted_macro_policy`)**:
   - **State Space (`NUM_ABSTRACT_STATES = 11,520`)**: Uses 3 `Context` buckets (`PRECOMBAT`, `POSTCOMBAT`, `BLOCK`) instead of 5 phases, operating directly on `GameState` via `MacroExecution` multi-step primitive action iterators.

### 4.6 Distributed Execution (`training/parallel.py`, `training/parallel_alphazero.py`)
- **`make_parallel_vec_env()`**: Supports `dummy` (`DummyVecEnv`), `subproc` (`SubprocVecEnv` with `start_method="spawn"` for Windows safety), and `ray` (`RayVecEnv` managing `RayEnvWorker` remote actors with `step_async` / `step_wait` pipelining).
- **`RaySelfPlayPool` & `RaySelfPlayWorker`**: Persistent Ray actors initialized with `torch.set_num_threads(1)` to avoid thread oversubscription. `play_games(ckpt, seeds, config)` partitions seeds round-robin across workers (`seeds[i::num_workers]`) and deserializes the CPU state dict per worker batch.

### 4.7 Tournament Engine, Wilson CIs & Bradley–Terry Elo (`tournaments/`, `evaluation/`)
- **`TournamentRunner`**: Alternates seats on odd `game_id` (`swap_seats=True`), cycles `(aggro, midrange)` and `(midrange, aggro)` (or all 4 pairs including mirrors when `include_mirrors=True`), enforces `max_steps=1000`, validates every action against `legal_actions()`, and dispatches `act_from_state(env, curr_player)` for search agents.
- **`wilson_score_interval()` (`evaluation/wilson.py`)**: Computes 95% Wilson intervals treating draws as `draw_weight=0.5` effective wins, clamped to `[0.0, 1.0]`.
- **`fit_bradley_terry()` & `fit_elo_with_bootstrap()` (`evaluation/elo.py`)**: Fits latent skill parameters $\theta_i$ via `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` minimizing L2-regularized negative log-likelihood (`l2_reg=1e-4` for strict convexity):
  $$\mathcal{L}(\theta) = -\sum_{i,j} w_{ij} \ln \sigma(\theta_i - \theta_j) + \frac{\lambda}{2} \sum_i \theta_i^2$$
  Rescales to Elo using $s = 400 / \ln(10) \approx 173.7178$ anchored at `1500.0`, and resamples `n_matches` rows with replacement `num_bootstraps=1000` times to produce `[ci_lower, ci_upper]` and `std_err`.

### 4.8 Potential-Based Reward Shaping (`src/micromagic/env/rewards.py`)
`ShapedRewardWrapper(gym.Wrapper)` implements Ng, Harada, & Russell (1999) potential-based shaping $\Phi(s)$:
$$\Phi(s) = 0.05 \cdot (\text{my\_life} - \text{opp\_life}) + 0.02 \cdot (\text{my\_power} - \text{opp\_power})$$
On non-terminal steps, returns `base_reward + (Phi(s') - Phi(s))`; on terminal or truncated steps, strictly returns `float(base_reward)` (`+1.0`, `-1.0`, or `0.0`).

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Automated Test Suite Verification
The repository contains **32 test files** (`26` in `tests/spec/`, `6` in `tests/integration/`). Running `pytest -q` across the full suite in this session passed with **`458 passed, 2 skipped, 3 warnings in 115.68s`**.
Key verified behaviors across the test suite:
- `test_contract.py` & `test_rules.py`: Frozen `OBS_DIM=925`, `NUM_ACTIONS=29`, `GameState` phase transitions, combat keywords (`FLYING`, `REACH`, `HASTE`, `TRAMPLE`, `VIGILANCE`, `DEATHTOUCH`, `LIFELINK`, `CANT_BLOCK`), spell templates, and `determinize()` hidden-information invariance.
- `test_fuzz.py`: Randomized mask fuzzing verifying `legal_actions()` agrees with `is_legal(a)` for all 29 actions across thousands of states.
- `test_dqn.py`, `test_alphazero.py`, `test_mcts.py`, `test_tabular_agents.py`, `test_reward_shaping.py`, `test_elo.py`, `test_wilson.py`, `test_tournament_launcher.py`, `test_play.py`.

### 5.2 Single-Core Environment Speed Benchmark (`results/benchmarks/env_speed_2026-11-08_intel-r-core-tm-i7-10750h-cpu-2-60ghz.json`)
Measured on `Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz` (Linux 6.8.0, Python 3.10.12, NumPy 2.2.6, pinned to CPU 0, 5 repeats × 300 games = 41,807 steps/repeat):
- **`engine` (`legal_actions() + step()`)**: `4,296.7` steps/sec median (min `2,753.9`, max `6,496.1`).
- **`agent_loop` (`legal_actions() + observe() + step()`)**: **`5,320.1` steps/sec median** (min `3,615.1`, max `5,770.0`), exceeding the `2,000` steps/sec target.
- **`clone()`**: `179.63 µs` per call (averaged over 200 mid-game states × 50 calls).
- **`determinize()`**: `664.03 µs` per call.

### 5.3 Multi-Process & Ray Parallel Throughput Benchmarks
1. **Vectorized Rollouts (`results/benchmarks/benchmark_rollouts.csv`, 5,000 steps/worker)**:
   | Backend | Workers | Total Steps | Elapsed (s) | Steps/sec | Speedup | Efficiency |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | `subproc` | 1 | 5,000 | 2.2901 | 2,183.48 | 1.000× | 1.000 |
   | `subproc` | 2 | 10,000 | 3.1294 | 3,195.66 | 1.464× | 0.732 |
   | `subproc` | 3 | 15,000 | 3.7510 | 4,011.90 | 1.837× | 0.612 |
   | `subproc` | 4 | 20,000 | 4.0903 | 4,893.85 | 2.241× | 0.560 |
   | `ray` | 1 | 5,000 | 8.4088 | 595.95 | 1.000× | 1.000 |
   | `ray` | 2 | 10,000 | 11.3206 | 884.42 | 1.484× | 0.742 |
   | `ray` | 3 | 15,000 | 12.7858 | 1,180.46 | 1.981× | 0.660 |
   | `ray` | 4 | 20,000 | 13.0994 | 1,527.54 | 2.563× | 0.641 |

2. **AlphaZero-Lite Ray Self-Play Scaling (`results/benchmarks/alphazero_scaling.csv`, 2 games/worker)**:
   | Workers | Games | Elapsed (s) | Games/sec | Env Steps/sec | Search Evals/sec | Speedup | Efficiency |
   | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | 1 | 2 | 5.3793 | 0.37 | 57.4 | 1,490.3 | 1.000× | 1.000 |
   | 2 | 4 | 5.5766 | 0.72 | 104.5 | 2,487.7 | 1.929× | 0.965 |
   | 4 | 8 | 5.7340 | 1.40 | 187.1 | 4,536.5 | 3.753× | 0.938 |
   | 8 | 16 | 6.8668 | 2.33 | 324.3 | 7,611.7 | 6.267× | 0.783 |
   | 16 | 32 | 8.9961 | 3.56 | 533.5 | 13,017.4 | 9.567× | 0.598 |

### 5.4 Baseline, MCTS, and Tabular Empirical Evaluations
- **Environment Bias Diagnostics (1,000 games each, `results/tabular/`)**:
  - `bias_random_v_random.csv`: `aggro` wins `30.0%` (`[0.261, 0.342]`) vs `midrange` `66.1%` (`[0.618, 0.701]`); in cross-deck `midrange_vs_aggro`, `midrange` wins `83.4%` (`88.4%` first, `78.4%` second).
  - `bias_heuristic_v_heuristic.csv`: `aggro` wins `39.8%` (`[0.356, 0.442]`) vs `midrange` `62.5%` (`[0.582, 0.666]`); in `aggro_vs_aggro`, first-player win rate is `69.6%` vs `33.6%` second.
- **MCTS vs Random (`results/mcts/mcts_vs_random_2026-11-08.json`, 100 games, 4 worlds × 64 sims, depth=10)**:
  - Overall win rate: **`81.0%`** (81/100, 95% Wilson CI `[0.7222, 0.8749]`, 0 draws, `3.71 s/game`).
  - By deck: `midrange` `96.0%` (48/50), `aggro` `66.0%` (33/50). By seat: `seat_0` `88.0%`, `seat_1` `74.0%`.
- **Tabular Agents vs Random (500 games each, `results/tabular/`)**:
  - `MC_seed42` (`mc_eval_summary.csv`): **`70.9%`** effective win rate (354W-145L-1D, 95% CI `[0.668, 0.747]`).
  - `SARSA_seed42` (`sarsa_eval_summary.csv`): **`66.3%`** effective win rate (330W-167L-3D, 95% CI `[0.620, 0.703]`).

### 5.5 Reward Shaping Ablation (`results/benchmarks/reward_ablation.csv`)
Matched-seed 4-step SARSA ablation (`seeds=[42, 123]`, `episodes=500`, `eval_games=100` vs `random` every 50 episodes, `include_mirrors=True`):
- **`terminal_only` at 500 episodes**: Seed 42 = `52.5%` (`[0.428, 0.620]`), Seed 123 = `53.0%` (`[0.433, 0.625]`), **mean = `52.75%`**.
- **`shaped` (`ShapedRewardWrapper`) at 500 episodes**: Seed 42 = `72.0%` (`[0.625, 0.799]`), Seed 123 = `77.0%` (`[0.678, 0.842]`), **mean = `74.50%`** (+21.75 percentage points over sparse terminal reward).

### 5.6 Artifact State Audit (`results/tournament/` & `runs/`)
- **Tournament CSVs in `results/tournament/`**: The committed `final_elo_ratings.csv`, `final_win_rates.csv`, and `final_pairwise_matrix.csv` currently contain a 2-game `random_a` vs `random_b` run (`1500.0` vs `1500.0` Elo, `0.5` win rate each), rather than a populated 5+ agent tournament output. No trained `runs/ppo/`, `runs/dqn/`, or `runs/alphazero/` checkpoints are committed in the repository.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

| Dimension | Trade-Off / Failure Mode | Implemented Countermeasure |
| :--- | :--- | :--- |
| **Imperfect-Information Search** | Standard MCTS over `GameState` peeks at the opponent's hidden hand and library order; PIMC ensemble determinization avoids peeking but suffers from *strategy fusion* (assuming future information is known within each world). | `GameState.determinize(player, rng)` sorts hidden pools before permuting to guarantee zero dependence on true hidden positions; `MCTSAgent` aggregates visit counts across `K` independent worlds. |
| **Non-Alternating Turn Order** | Standard two-player MCTS assumes alternating `0 -> 1 -> 0` turns; in MTG, `DECLARE_BLOCKERS` transfers control to `1 - active` mid-turn. | Every `Node` stores `node.player = state.current_player()`, and backup negates/preserves `value` based on `parent.player == perspective`. |
| **Action Masking in Off-Policy DQN** | SB3 `DQN` samples illegal actions during $\epsilon$-greedy exploration and bootstraps $\max_{a'} Q(s', a')$ over illegal actions, corrupting Q-targets. | `MaskableDQN` masks exploration sampling, sets illegal Q-values to `-inf` in `MaskableDQNPolicy.predict()`, stores `next_masks` in `MaskableReplayBuffer`, and maps all-masked terminal `-inf` to `0.0`. |
| **Heuristic Leaf Value Saturation** | If a heuristic evaluator returns `±1.0` for non-terminal states, PUCT search cannot distinguish an actual win from a favorable board and avoids lethal lines. | `evaluators.py` caps `board_value()` at `BOARD_VALUE_CAP = 0.6`, reserving `±1.0` strictly for `terminal_value()`. |
| **Dual Tabular Abstractions** | Two parallel macro-abstraction packages exist (`src/micromagic/tabular/` with 19,200 states / `(obs, mask)` execution vs `src/micromagic/abstraction/` with 11,520 states / `GameState` execution). | `MonteCarloAgent` and `SarsaAgent` standardize on `micromagic.tabular` so they satisfy the `(obs, mask)` `Agent` contract without needing raw `GameState` access. |
| **Multi-Process IPC Overhead** | `RayVecEnv` (`1,527.54` steps/s at 4 workers) is ~3.2× slower than `SubprocVecEnv` (`4,893.85` steps/s) for cheap single-step env calls due to Ray actor RPC serialization per step. | `RaySelfPlayPool` instead parallelizes entire self-play *games* (where each game runs 32+ MCTS simulations per decision), achieving `9.567×` speedup at 16 workers. |
| **Deck & First-Player Bias** | `midrange` beats `aggro` 83.4% under random play, and seat 0 has a strong first-turn advantage. | `MatchupWrapper`, `TournamentRunner`, and `by_deck_and_seat()` rotate all agents through both decks and both seats and report disaggregated Wilson CIs. |
