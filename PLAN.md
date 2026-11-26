# TFT roll-down engine — project plan

Working title. A computer-vision pipeline that reads recorded TFT games into a per-round state
log, plus an "options" decision engine that judges when to hold gold, level, or roll down.
Offline analysis of my own recordings only — never runs during a live game.

Goals, in order:
1. Learn the ML components hands-on (CNNs, embeddings, fine-tuning, sequence models).
2. Ship a portfolio piece for Riot: public repo, write-up, demo video.

---

## Ground rules

- **Exact counts only.** Every round, scout all 7 boards (board + bench) at the same moment
  (right after the planning phase starts). No estimating unseen boards.
- **Fixed capture setup.** Default HUD scale and the same OBS settings for every recording.
  Window size can vary; shapes without a region map are refused.
- **Split by whole games**, never random frames (frames from the same game leak into each
  other):
  - **train** games — anything goes.
  - **validation** game — iterate against it as often as I like.
  - **locked test** game — scored only once at the end of each phase; no tuning loop (mine,
    Optuna's, or an agent's) ever sees it. Every "Done when" below is measured here.
- **Gold labels are read-only** to anything that tunes against them.
- **One contract between vision and engine:** the per-round state JSON (schema below). The
  engine and strength model can be built on hand-made JSON before the vision is finished.
- **Per-set config.** Pool sizes, shop odds, and icons live in `config/<set>.json`, so a new set
  is a config change, not a code change.
- Before relying on them, check: Riot developer policy, the current set's pool sizes and
  shop odds, and what scouting actually shows (opponent gold orbs, augments, streak icon).

---

## Phases

Each phase ends with a measured result from the eval harness, not "it seems to work".

### Phase 0 — Foundations
- Repo, Python env (`uv`), PyTorch with MPS on the Mac.
- Riot dev key; script that pulls `tft-match-v1` data for my recorded games (final boards
  = free ground truth for the last scouting pass).
- CommunityDragon icons for the current set (units, traits, items, augments).
- `config/regions_<aspect>.json` (e.g. `regions_16x10.json`): a pixel box for every 2D element,
  one map per aspect ratio; frames are scaled to the map's size, so any window size works.
  Plus a script that draws the boxes on a frame so I can check them by eye.
  Next: a 16:9 map for online VODs — first test whether edge-anchored boxes can cover
  every shape with one map.
- Record 3+ games following the scouting protocol.

**Done when:** 3 recordings + their match JSON + a region overlay image that lines up.

### Phase 1 — Eval harness and labels (before any model)
- Frame sampler: video → frames at a chosen fps (OpenCV / ffmpeg).
- Gold labels for one validation game and one locked test game: HP, gold, level, stage, shop
  slots, traits, augments, item bench (Label Studio, or a small labeling script).
  Include the hard frames on purpose: team planner open, planner-highlighted shop cards,
  tooltips and hover popups.
- `eval.py --split val|test`: runs every extractor against the gold labels, prints per-field
  accuracy, appends one row to `eval/results.csv` (date, git hash, split, field, method,
  accuracy).
- Failure gallery: every miss is saved to `eval/failures/<field>/` as the crop plus
  predicted vs true label, so I can scroll through them and see the pattern.

**The improvement loop** (most valuable first):
1. Read the failure gallery → label more examples of exactly what fails → retrain.
2. Change the model myself → the validation score says whether it helped.
3. Hyperparameter sweeps with Optuna against the validation score only.

**Done when:** `eval.py` runs end to end on both splits and reports a baseline for every
field, with failures written out.

### Phase 2 — Digit reader (learn: CNNs, training loops, backprop)
- Crop digits for HP, gold, level, stage, rerolls.
- Baseline: template matching. Then a tiny CNN written from scratch in PyTorch.
- Labels are nearly free: stage numbers follow a known sequence; gold/HP changes are
  constrained.

**Done when:** ≥99.5% per-field accuracy on the test game, CNN vs template compared.

### Phase 3 — Shop text and icon matching (learn: transfer learning, embeddings, nearest neighbour)
- **Shop slots are read from the card's text** (unit name + cost along the bottom edge),
  not by comparing portraits. Names are checked against the set's unit list, and the
  cost number is cross-checked against that unit's known cost.
- Shop card rules (what we see is the only truth — never infer what isn't on screen):
  - **Wisps** (Set 18's "charms", e.g. Golden Goose) appear only in the rightmost slot,
    in every other shop per Riot's set overview (every shop at 5 Blossoms). A Wisp is not
    a unit. Riot's wording suggests it covers a unit already drawn into the shop, but which
    unit is unknowable until the Wisp is bought or expires — so count the unit only once
    it's actually visible, never guess. (For the Phase 7 simulator: a Wisp slot may still
    hold a hidden draw from the pool.)
  - **Empty slots** (already bought) show a placeholder → no unit.
  - **"2" in a diamond** on the middle-left of the card: the unit takes two board slots.
    Record it as `board_slots: 2`; it is still one copy for pool counting. The diamond on
    the card is the source of truth; `config/set18.json` lists the known ones (Elder Dragon,
    Lux — possibly incomplete) as a cross-check.
  - **Gems on top of the card** (small triangle / circle) only show the cost tier. Ignore
    them; **cost comes from the number on the name strip** at the bottom of the card.
  - **Shimmer** = I already own a copy. It's an animation, so it needs several frames to
    detect (Phase 5); a single frame can't be trusted for it.
- DINOv2 embeddings vs CommunityDragon reference icons → nearest match for the trait panel
  (+ counts via the digit reader), augments and item bench.
- Plain template / pixel checks for gold orbs and streak icon.
- Read fixed regions only; never search the whole frame for unit icons. That alone keeps
  the team planner's unit portraits out of the shop and board counts.
- Occlusion gate: per region, detect anything drawn over it (team planner panel, tooltips,
  hover popups, menus). A covered region is marked unknown for that frame and smoothing
  fills it in — never guessed.
- Planner-highlighted shop cards must still read as the right unit: add highlighted
  examples to the references.
- Output: per-round state JSON with all 2D fields filled.

**Done when:** ≥99% on shop slots and items on the test game.

### Phase 4 — Board reading (learn: fine-tuning, augmentation, CNN vs ViT)
- Find health bars with classical CV (colour + shape); they anchor each unit. Team planner
  portraits have no health bars, so they are never counted as board or bench units.
- Star pips and unit items: crops near the bar, matched with the Phase 3 matcher.
- Unit identity, option A: DINOv2 crops vs 5–20 labelled reference crops per unit.
- Option B (if A falls short): fine-tune a small ViT and an EfficientNet on the same crops;
  compare.
- Auto-labels: units I buy (known from the shop) and final boards from the match API.
- Fallback only if bars fail on crowded boards: RF-DETR single-class "unit" detector.

**Done when:** copies-out per unit matches hand counts on held-out scouting snapshots.

### Phase 5 — Continuous video (learn: sequence models, attention over time)
- Smoothing first: majority vote over recent frames for every field.
- Events: reroll, buy, sell, combine, item slam, augment pick, fight won/lost.
- Weak labels from state diffs (e.g. reroll = all 5 shop slots change and gold −2),
  hand-corrected; then a GRU / small transformer over per-frame DINOv2 features.
- Output: an event log per game.

**Done when:** event F1 on the test game beats the rule-based diff baseline.

### Phase 6 — Strength model (learn: Bradley-Terry, logistic regression, calibration)
- Item-on-unit ratings: start from published stats (tactics.tools, MetaTFT), entered by hand
  or via an export the site offers, with patch and rank filter recorded in config. Bots
  hitting their pages are what their terms usually forbid, not using the numbers. Later,
  compute my own from `tft-match-v1` and compare (one request per match; the dev key allows
  100 per 2 min, so ~3,000 matches an hour at most). Either way treat them as relative: final-board data
  favours winning boards.
- Board-value features: units, stars, item ratings, level, gold bracket, HP, streak.
- Fit feature weights to round outcomes read off the scoreboard (who lost HP).

**Done when:** predicts held-out round outcomes better (log loss) than a level-only baseline.

### Phase 7 — Shop simulator and options engine (learn: Monte Carlo, real options)
- Shop simulator that draws slot by slot without replacement from the real pool.
- The pool changes between draws, and the simulator must track it:
  - **Within one shop:** 5 slots drawn without replacement.
  - **Across rerolls:** unbought cards go back into the pool, bought ones leave. So a
    roll-down is close to sampling *with* replacement, minus what I buy.
  - **Selling** puts copies back: 1 for a 1★, 3 for a 2★, 9 for a 3★. A contested unit
    gets easier to hit the moment someone sells it.
  - Units sitting in other players' shops are out of the pool (unobservable; small error).
  - Scouting fixes copies-out once per round. Sells by others between scouting passes are
    missed until the next pass, while my own buys and sells are known from the event log.
- Validate it against real shop sequences from Phase 3 (distribution test).
- HP-loss baseline: damage = stage base + per surviving enemy unit. Starting numbers (Set 11
  rules, unverified for Set 18): stage base 2 / 5 / 8 / 10 / 12 / 17 for stages 2–7.
  Check and refit against my recordings: every lost fight gives (stage, survivors, HP lost),
  for me and for every opponent's HP drop on the scoreboard.
- Engine: each round choose hold / level / roll. Payoff = expected placement.
  Cost of waiting = P(lose) from the strength model × HP-loss baseline. Hit odds =
  simulator given exact copies out. First a one-round lookahead baseline, then forward
  simulation + Longstaff–Schwartz regression; it has to beat the baseline to earn its keep.
- Charts: roll / don't-roll boundaries vs copies out, level, gold.

The simulator needs no vision, so it can be built any time (good for breaks from labelling).

**Done when:** simulator passes the distribution test; engine produces recommendations for
every round of a recorded game.

### Phase 8 — Analysis and write-up
- Engine recommendations vs what I actually did vs where I placed.
- Simulated counterfactuals (be explicit that real games can't be replayed).
- Blog post, demo video of the overlay running on a recording, clean public repo.

---

## Per-round state (contract)

```json
{
  "stage": "4-2",
  "me": {"gold": 52, "level": 7, "xp": [12, 60], "rerolls": 0,
         "shop": ["UnitA", "UnitB", "UnitC", "UnitD", "UnitE"],
         "augments": ["..."], "traits": {"TraitX": [2, 4]}},
  "players": [
    {"slot": 1, "hp": 64, "level": 7, "streak": "win3", "gold_bracket": 30,
     "augments": ["..."], "item_bench": ["Sword", "Bow"],
     "board": [{"unit": "UnitA", "stars": 2, "items": ["ItemX"]}],
     "bench": [{"unit": "UnitB", "stars": 1}]}
  ]
}
```

---

## Stack

Python 3.12, `uv`, PyTorch (MPS), OpenCV, ffmpeg, `transformers`/`timm` (DINOv2, ViT,
EfficientNet), Label Studio, pandas, matplotlib, pytest. RF-DETR only if Phase 4 needs it.

## Layout (create folders when a phase needs them)

```
config/      <set>.json, regions_<aspect>.json
data/        recordings, frames, labels, match JSON   (gitignored)
eval/        gold labels, eval.py, results.csv
src/         capture, read2d, board, events, strength, sim, engine
notebooks/   exploration only
```
