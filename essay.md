# The Story of Checking Our Chess Robot — Everything We Did and Found

*Written in plain words so anyone can follow. Every claim below has an experiment behind it — the file that proves it is named in [brackets]. All proof files live in `local_analysis/out/`.*

## 1. What the project is

We built a chess robot called **CogniMax**. Normal chess robots assume their opponent plays perfectly, so they never set traps — a perfect opponent never falls for one. CogniMax instead asks a "human imitator" program (maia3) *"what would a player of THIS skill level actually do here?"* and then picks the move with the best expected result against that specific player — even a slightly "worse" move, if the opponent will probably stumble into it.

**The two research questions:**
- **H1:** Does CogniMax beat weak opponents in fewer moves than a regular Stockfish gets the job done?
- **H2:** Does the robot set fewer traps as opponents get stronger (because smart players see through them)?

**The fairness rule (decided this session):** the comparison robot is **full-strength Stockfish thinking at exactly the same depth as CogniMax** — same brainpower, different philosophy. We do NOT use a weakened Stockfish anywhere. That way, if CogniMax wins faster, the only possible reason is its trap-aware thinking, not extra muscle. (An early pilot, run1, tried weakened Stockfish; it had problems and its data is thrown away.)

## 2. What we did while the big experiment runs elsewhere

A tuning run ("sweep2") is busy on Google's computers. Instead of waiting, we used this computer to **check everything we had ever assumed** — and we found about **28 settings and claims that had never been tested** [EVIDENCE_AUDIT.md]. Then we tested everything testable, using three tools:

1. **The decision diary.** Old runs saved, for every move, what the robot considered, how it scored each option, and what it predicted the opponent would do. We can *replay* those decisions under different settings without playing new games — thousands of experiments in minutes [decision_replay.md].
2. **Real Stockfish on this machine** — for settings questions that need a real engine but no human-imitator [stockfish_studies.md, pool_ablation.md, quickeval_fidelity.md, hypothesis_tests.md].
3. **An independent checker** — separate code, written to *attack* our numbers, re-computed every headline result. **All 15 of 15 matched.** It also caught five small wording mistakes, now fixed [verification_pass.md]. We also checked the chess library's official manual to confirm we use it correctly.

And the most important habit: **we wrote our predictions for sweep2 down BEFORE seeing its results** (eight of them, sealed in FINDINGS.md §5). When sweep2 finishes, we grade ourselves. You can't fool yourself if the envelope is already sealed.

## 3. What we found — with the evidence

**The robot's probability estimates are honest.** When it says "70% chance my opponent goes wrong here," that's about how often they really do. Checked on ~1,900 real decisions; predicted vs actual error rates match within 2% at every skill level. The two old runs (different robot versions) agree [predictor_calibration.md, sweep1_analysis.md §4].

**But it's partly blind against beginners.** To save time it ignores opponent replies it rates below 2%. Against 600-level players, **1 in 8 actual replies was a move the robot never considered** (vs 1 in 35 at 2000-level). Beginners are chaotic; that chaos is where traps should shine, and it's exactly where the robot sees least [predictor_calibration.md, bootstrap_ab.md].

**It thinks much harder than it needs to.** Cutting the position-judging budget from 20,000 to 10,000 steps (even 6,000) barely changes any answer — the error is ten times smaller than any margin the robot cares about. Tested twice on independent position samples. Roughly **2–3× speed, free** [stockfish_studies.md, stockfish_studies_v2.md].

**One "safety" setting does nothing; a neighboring one is actually the trap throttle.** MAX_SACRIFICE (how much a trap may risk) never changes which good moves are available — totally safe across its whole range [pool_ablation.md]. But the old sweep1 data shows it **controls how OFTEN traps happen**: raising it 0.10→0.25 took traps from 0.4 to 3.9 per 100 moves, at almost zero cost in quality or speed [sweep1_analysis.md §3]. If we want a strong trap signal, this is the dial.

**The robot's "menu" of candidate moves is good, but the top-4 shortlist is too short.** The full menu contains the truly best move ~97.5% of the time; the objective top-4 only ~78–83% of the time. Widening the shortlist to 6 has a real mechanical reason to help [stockfish_studies.md + v2].

**The tie-break rule really works — proven forensically.** A new rule ("among nearly-equal moves, prefer the one opponents flub most") was supposed to be active in sweep1. We checked every one of 3,096 decisions: in 205 of them the rule and plain "best score" disagree — and the log matches the rule **205 out of 205 times**. The older run2 robot, by contrast, matches plain "best score" 1,925/1,925 — so we now have an exact fingerprint of both robot versions [decision_replay.md, sweep1_analysis.md §2].

**Our experiment was too small to prove its own headline — so we redesigned it.** Game lengths wobble by ±8 moves from pure luck. With 100 games per group you can only detect differences of ~4–6 moves; against beginners we'd seen just 1–2. So the next run tests the **overall trend across skill levels** plus **per-move statistics** (thousands of data points), and plays extra games at the weakest levels [power_analysis.md, RUN3_DESIGN.md].

**The data itself is real.** We rebuilt 120 positions from the old games and re-ran real Stockfish on this machine at identical settings: the logged evaluations match (typical difference: 0.0000) [hypothesis_tests.md].

## 4. The honest surprises about the hypotheses themselves

We tested H1 and H2 directly on the old run2 games. Pilot data, old robot version, only 10 games per group — but worth stating plainly [hypothesis_tests.md]:

- **H1, surprise:** CogniMax beat the fair Stockfish at EVERY skill level — good! — but the advantage **grew** with opponent strength (tiny at 600, biggest at 1800) instead of shrinking. The likely reason is already in our data: beginners blunder against *any* sensible move, so plain Stockfish crushes them almost as fast — there's nothing extra to exploit. Stronger players only err under pressure, and applying pressure is exactly CogniMax's specialty.
- **H2, surprise:** trap usage was roughly **flat** across skill levels, not declining. Three caveats give it a fair chance in the next run: the old robot lacked the tie-break rule (the part designed to adapt trap-taking to skill — now proven live), the trap throttle was set low, and the opponent's "dice-rolling" setting keeps even strong imitated players error-prone.

**What this means for the research:** the next big run should be framed as **measuring the shape of the advantage curve**, not assuming it falls. "The exploitative advantage grows with opponent skill (in this range)" would be a genuinely interesting finding — arguably more interesting than the expected one. Good science reports the curve it finds.

## 5. Decisions taken (each traceable to evidence)

1. **Fair control confirmed everywhere**: matched-depth full-strength Stockfish at every level; all weakened-Stockfish machinery retired [plan.md §5, RUN3_DESIGN.md].
2. **A setting changes only if TWO independent sources agree** — sweep2's games AND our local studies [RUN3_DESIGN.md gate table].
3. **Spend the discovered speed savings on more games** — 150 per group at the two weakest levels.
4. Likely config changes, pending sweep2's confirmation: leaf budget 20k→10k, shortlist 4→6, menu 12→16; trap throttle up only if the trap-rate story is a priority.
5. **Next run logs more**: the opponent-prediction lists *before* trimming, more decimal places, program versions — everything that made this week's "free experiments" possible, made permanent [RUN3_DESIGN.md §4].
6. Statistical test for the headline curve chosen and already implemented (a permutation trend test — the standard textbook ones turned out not to fit our design; we checked the current scipy manual) [hypothesis_tests.py].

## 6. What's still open

- **sweep2** (running): when it lands, `sweep_crosscheck.py` grades our eight sealed predictions, then the final configuration gets locked.
- **Two small studies** need one program installed (maia3 on this machine): how much prediction mass the trimming really discards, and whether the small imitator model is good enough.
- The final report writes itself from these files: every number above has a script, a data file, and an independent check behind it.

## One-sentence summary

We audited every assumption in the project, proved the robot's predictions honest and its data real, found it over-thinking and slightly beginner-blind, identified the actual trap dial, redesigned an underpowered experiment into one that can speak clearly — and discovered, honestly, that the advantage may grow rather than shrink with opponent skill, which the next run will now measure properly.
