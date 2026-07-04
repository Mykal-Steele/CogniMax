"""Chapter prose for the CogniMax formal report, grounded in RESEARCH.md,
docs/plan.md, and docs/continuation_plan.md. Numbers that
data_aggregate.py computed are interpolated here so they cannot drift from
report_data.json. Style rules for this file: no em dashes, no meta
commentary about the document itself, short paragraphs, one idea per
paragraph, figures carry the numbers so prose does not repeat what a
caption already says.

Each function returns a list of (kind, text) tuples that build_docx_report.py
walks to emit the document: kind is one of "p" (paragraph), "h2", "h3",
"bullet", or "figure".
"""
import json
from pathlib import Path

DATA = json.loads((Path(__file__).resolve().parent / "data" / "report_data.json").read_text())


def _speed(run, elo):
    for s in DATA["speed_and_effect_size"].get(run, {}).get("speed_tests", []):
        if s["opponent_elo"] == elo:
            return s
    return None


def _think(run):
    for r in DATA["think_time"]:
        if r["run"] == run:
            return r
    return None


# ---------------------------------------------------------------------------
ABSTRACT = [
    ("p",
     "CogniMax is a chess engine that models the opponent instead of "
     "assuming perfect play. It pairs maia3, a neural network trained on "
     "Lichess blitz games to predict human moves at a given Elo rating, "
     "with Stockfish as a position evaluator, inside an "
     "expectimax search. Rather than always choosing the objectively best "
     "move, CogniMax weighs each candidate by how the opponent is likely "
     "to respond, and will play a weaker move if it is likely to provoke "
     "a mistake."),
    ("p",
     f"Across six runs and two hyperparameter sweeps, CogniMax has beaten "
     f"a matched-depth Stockfish control in fewer moves at every Elo band "
     f"tested (600 through 2000), and the advantage grows with opponent "
     f"strength rather than shrinking. Run 4, the largest dataset (1,600 "
     f"games), found the effect significant at 6 of 8 bands, with Cliff's "
     f"delta rising from {_speed('run4',600)['cliffs_delta']:.2f} at Elo "
     f"600 to {_speed('run4',2000)['cliffs_delta']:.2f} at Elo 2000. A "
     f"follow-up paired run (Run 5) closed out the two bands that had "
     f"fallen short of significance."),
    ("p",
     "These results carry an important limitation. In every game "
     "played, the same model predicts the opponent's moves and also "
     "plays them, which makes the search close to optimal against that "
     "specific opponent by construction, regardless of whether "
     "predicting human blunders is meaningful at all. This circularity "
     "is the project's central open problem, addressed in Chapter 8. "
     "Run 6, testing an adaptive risk schedule, is about 63% complete "
     "after a system crash; its results are provisional."),
]

# ---------------------------------------------------------------------------
def intro():
    return [
        ("p",
         "A conventional chess engine assumes its opponent will find the "
         "objectively best reply to every move. That assumption is correct "
         "against another strong engine, but it leaves value on the table "
         "against a human or any player who does not play perfectly. A "
         "standard engine will never walk into a slightly worse position "
         "to set a trap, because under the perfect-opponent assumption "
         "traps never work."),
        ("p",
         "CogniMax removes that assumption. It asks maia3 what a player at "
         "a given Elo rating actually tends to play in a position, then "
         "picks the move that maximizes expected outcome against that "
         "predicted distribution of replies rather than against a "
         "hypothetical perfect opponent."),
        ("h2", "Research questions"),
        ("bullet", "H1: CogniMax wins in fewer moves than a matched-depth "
                    "Stockfish control, with the largest margin at low "
                    "Elo, on the logic that weak opponents are the "
                    "easiest to exploit."),
        ("bullet", "H2: CogniMax's exploitation of the opponent scales "
                    "inversely with opponent strength, measured primarily "
                    "as the predicted blunder probability of the moves it "
                    "chooses, and secondarily as trap usage, both expected "
                    "to fall as opponent strength rises."),
        ("bullet", "H3: when CogniMax plays a trap, the probability the "
                    "opponent falls for the specific anticipated reply "
                    "declines as opponent strength rises."),
        ("p",
         "The original proposal expected H1's advantage to shrink as Elo "
         "rises, on the logic that weak opponents are easy to beat by any "
         "method. The data shows the opposite across every run that "
         "tested the full range: the advantage grows with Elo instead."),
        ("h2", "Why the control is matched-depth Stockfish"),
        ("p",
         "An early pilot (Run 1, Chapter 4) used Stockfish limited to a "
         "target Elo as the control, following the original brief. That "
         "control was dropped: Stockfish's own strength limiter has a "
         "floor around Elo 1320, so it cannot represent a 600 or 1000 Elo "
         "opponent, and where it can be set, its internal Elo scale does "
         "not line up with maia3's human-calibrated one. A Stockfish "
         "instance set to Elo 1900 scored roughly 80% against a maia3 "
         "opponent also set to 1900, meaning the two ratings are not "
         "comparable. From Run 2 onward, the control is full-strength "
         "Stockfish searching at the same depth CogniMax uses to generate "
         "candidates (depth 8). Both engines see the position equally "
         "deeply. The only difference is the move-selection policy."),
    ]


def literature():
    return [
        ("p",
         "CogniMax combines two lines of prior work: models that predict "
         "human chess behavior, and game-theoretic approaches to "
         "exploiting a known, suboptimal opponent."),
        ("h2", "Human behavior models"),
        ("h3", "Maia"),
        ("p",
         "Maia [1] was the first widely used network trained specifically "
         "to predict human moves rather than to play strong chess, with a "
         "separate model for each Elo band. This is the core idea CogniMax "
         "depends on: a calibrated model of what a specific skill level "
         "actually plays, not what it should play."),
        ("h3", "Chessformer, the maia3 model"),
        ("p",
         "maia3 [2] is a transformer successor to Maia, trained on Lichess "
         "blitz games with continuous Elo conditioning across 0 to 5000 "
         "rather than fixed rating bins. In CogniMax it "
         "plays two roles at once: it is the predictor inside the search, "
         "and it is also the simulated opponent making moves in every game "
         "to date. Chapter 8 covers why that overlap is the project's most "
         "important open problem."),
        ("h3", "maia2"),
        ("p",
         "maia2 [3] is a documented, MIT-licensed fallback predictor if "
         "maia3's internals change or break, since those internals are "
         "undocumented and not exposed through its UCI interface. Its "
         "usable Elo range saturates between 1100 and 2000, so it is not a "
         "fit for a study whose lowest band is 600."),
        ("h2", "Exploiting a known opponent"),
        ("h3", "Safe Opponent Exploitation"),
        ("p",
         "Ganzfried and Sandholm [4] formalize the trade-off CogniMax's "
         "risk-factor parameter implements directly: how much expected "
         "value should a strategy give up against a perfect opponent to "
         "gain value against a known, imperfect one. CogniMax's sacrifice "
         "bound (a candidate move may never give up more than a fixed "
         "amount of evaluation) and its risk-factor dial (how confident "
         "the model must be before it plays into a predicted blunder) are "
         "a direct implementation of that trade-off."),
        ("h3", "antimaia"),
        ("p",
         "antimaia [5] is the closest existing system and CogniMax's most "
         "direct precedent: an expected-value engine built to play against "
         "Maia, reported to win roughly twice as fast as plain Stockfish "
         "against Maia-1900 by weighting each candidate move by the "
         "opponent's predicted reply probability rather than assuming "
         "best play. CogniMax's forced-mate override, playing the direct "
         "mating line whenever one is available rather than continuing to "
         "weigh trade-offs it no longer needs, is modeled on antimaia's "
         "design. CogniMax extends it with Elo conditioning and an "
         "explicit trap-classification and risk-tuning system."),
        ("p",
         "antimaia's published results are narrower in scope than "
         "CogniMax's. The headline result comes from 400 games spread "
         "across four matchup configurations (100 games each), with "
         "Maia at one fixed rating, 1900, as the human-like reference "
         "point throughout, so how the result generalizes to other "
         "skill levels was untested there; CogniMax's equivalent claim "
         "instead rests on 8 Elo bands from 600 to 2000, each with its "
         "own control (Chapter 4). CogniMax's comparable risk dial, the "
         "risk-factor lambda, was checked separately: an offline replay "
         "of 16 real trap positions confirmed it behaves as a clean, "
         "monotone threshold (verified directly against the replay's "
         "raw output, zero violations across all 64 position-by-Elo "
         "series), and a separate exploratory sweep at Elo 600 and 1600 "
         "found the risk-seeking setting (lambda = +16) winning in fewer "
         "moves on average than the risk-averse setting (lambda = -16) "
         "at both bands, with only 8 games per cell, well below a "
         "powered sample. Run 6 (Chapter 4) tests an Elo-dependent "
         "schedule partly in response. One antimaia design choice "
         "CogniMax carries over "
         "unchanged: switching abruptly from probability-weighted move "
         "selection to forced mating play once a forced win is found. "
         "CogniMax's forced-mate override (Chapter 3) has the same "
         "discontinuity and has not been separately evaluated for it."),
        ("h2", "Move-quality methodology"),
        ("h3", "The chess.com and Lichess accuracy formula"),
        ("p",
         "The published formula [6], 103.1668 times e to the power of "
         "negative 0.04354 times average centipawn loss, minus 3.1669 "
         "(clamped to 0 to 100), converts move quality into a 0 to 100 "
         "accuracy score. CogniMax's logging pipeline implements this "
         "formula, but feeds it centipawn-loss values from a much "
         "shallower search than the formula assumes, which makes the "
         "resulting numbers unreliable (Chapter 6 and Chapter 8)."),
        ("h3", "Retrospective move-endorsement analysis"),
        ("p",
         "A standard technique, used in the original Maia paper [1], for "
         "testing a move-selection hypothesis against real human data "
         "without playing new games: find positions where two candidate "
         "policies disagree, then measure how often each move is followed "
         "by an opponent mistake in real recorded games. Chapter 9 "
         "describes this as the planned method for testing CogniMax "
         "against real human play rather than a simulation of it."),
    ]


def system_design():
    return [
        ("p",
         "CogniMax's search algorithm is Skill-Conditioned Exploitative "
         "Search (SCES): a depth-limited expectimax search built from two "
         "engines. maia3 [2] supplies the probability distribution over "
         "the opponent's likely replies at each node. Stockfish [7] "
         "supplies the position evaluation at the leaves. The game loop "
         "itself is built on python-chess [8] for board representation "
         "and legal-move generation."),
        ("h2", "The search tree"),
        ("p", "At a fixed depth of 3 plies, the search alternates:"),
        ("bullet", "Our move: a max node over up to 8 root candidates, "
                    "drawn from a Stockfish multipv list, filtered so no "
                    "candidate gives up more than 0.15 win-expectation "
                    "versus the best move, then narrowed to the 4 "
                    "objectively best plus the 4 most exploitable of the "
                    "rest."),
        ("bullet", "Opponent reply: a chance node populated by maia3's "
                    "predicted policy at the target Elo, with replies "
                    "below 5% probability pruned and the rest renormalized "
                    "(raised from an original 2% cutoff after the "
                    "hyperparameter sweeps in Chapter 4 found the more "
                    "aggressive pruning cut compute by about 39% with no "
                    "measurable cost to outcomes)."),
        ("bullet", "Our response: a second max node over the top 2 "
                    "candidates."),
        ("bullet", "Leaf evaluation: a Stockfish win-expectation score "
                    "from CogniMax's point of view."),
        ("p",
         "Two safeguards bound this search. Candidates are drawn only "
         "from Stockfish's own multipv list and risk-bounded, so CogniMax "
         "can only choose among moves that are already objectively sound. "
         "A forced-mate override, modeled on antimaia [5], makes CogniMax "
         "play a direct mating line whenever Stockfish reports one is "
         "available, instead of continuing to weigh trade-offs in an "
         "already-won position."),
        ("h2", "Trap classification"),
        ("p",
         "Every root candidate carries an objective score (the Stockfish "
         "evaluation) and an expected-value score (the SCES expectation "
         "against the predicted opponent). A candidate that gives up "
         "objective evaluation by more than a margin, but has upside "
         "beyond that same margin if the opponent errs, is a trap "
         "candidate. If it wins on expected value and gets played, the "
         "move is logged as a played trap. If a trap candidate existed "
         "but a safer move scored higher, meaning the model judged this "
         "opponent too likely to find the refutation, the move is logged "
         "as a rejected trap. When no candidate in the position meets the "
         "trap definition at all, the decision is simply safe, regardless "
         "of whether the move played happens to be the objectively best "
         "one."),
        ("h2", "The risk-factor dial"),
        ("p",
         "A later addition, the risk factor (lambda), lets the "
         "chance-node aggregation shift toward risk-seeking or "
         "risk-averse behavior. At lambda = 0, the default through Run 4 "
         "and Run 5, the engine is a plain expectation maximizer. "
         "At lambda = -16, offline analysis shows it will only accept a "
         "trap with roughly 97% predicted success. At lambda = +16, that "
         "threshold drops to roughly 7%, a long-shot gamble. Run 6 tests "
         "an Elo-dependent schedule for this dial instead of one fixed "
         "value."),
        ("p",
         "The three categories just defined (safe, trap rejected, trap "
         "played) already separate the data sharply: in Run 4, the "
         "opponent's very next move was itself a mistake after 23% of "
         "safe moves (n = 13,074), 84% of rejected-trap decisions "
         "(n = 2,152), and 70% of played traps (n = 311), shown in "
         "Figure 3.1 below."),
        ("figure", "decision_blunder_rate.png",
         "How often the opponent's reply was itself a mistake, split by "
         "what kind of decision CogniMax made."),
    ]


def methodology():
    return [
        ("p",
         "The project ran six numbered experiments and two hyperparameter "
         "sweeps between 10 June and 2 July 2026. Several runs existed "
         "specifically to fix a problem found in the one before them."),
        ("h2", "Run 1: pilot, discarded"),
        ("p",
         "Used the weakened-Stockfish control from the original brief at "
         "5 Elo bands (600, 1300, 1500, 1700, 1900), only one of which "
         "(600) carried over to the eventual 8-band design. CogniMax won "
         "every game at every band, but the control mixed a non-Stockfish "
         "opponent below Elo 1300 with a Stockfish opponent above it, "
         "confounding the comparison. Its data was not used for analysis; "
         "it is the reason the matched-depth control in Chapter 1 "
         "exists."),
        ("h2", "Sweep 1 and Sweep 2: hyperparameter search"),
        ("p",
         "Two rounds of one-factor-at-a-time sweeps at Elo 800, with 10 "
         "games per arm in most cases (5 to 20 in Sweep 2, and a single "
         "game for the depth-5 arm, cut short because of its cost), "
         "tested the engine's tunable parameters. No "
         "single arm survived correction for multiple comparisons at this "
         "sample size, but a pattern held: several parameters could be "
         "relaxed with no measurable cost to outcomes and a real drop in "
         "computation, and the sacrifice-bound parameter behaved as a "
         "clean trap-volume dial. Raising it from 0.10 to 0.25 took the "
         "trap rate from about 0.4 to 3.9 per 100 decisions at almost no "
         "cost in objective quality. Sweep 2 validated a bundle of "
         "candidate settings, adopted for Run 3 onward."),
        ("h2", "Run 2: first valid baseline"),
        ("p",
         "The first run to use the corrected control across all 8 bands, "
         "with pure argmax move selection, confirmed by replaying all "
         "1,925 logged decisions. Both engines won close to every game, "
         "but CogniMax finished faster at every band, and the advantage "
         "rose from about 2 moves at Elo 600 to about 14 moves at Elo "
         "1800, the reverse of the predicted shape. This result triggered "
         "the local verification campaign described below and the "
         "redesign that became Run 3."),
        ("h2", "Run 3: redesigned engine, validation scale"),
        ("p",
         "Introduced the current tie-break rule (among near-equal "
         "expected-value candidates, prefer the one with the higher "
         "predicted opponent-error probability) and adopted the Sweep 2 "
         "bundle. Run at validation scale, 10 games per condition, before "
         "committing to a full run. Only Elo 1600 reached significance at "
         "this sample size, and Elo 600 inverted on the median, "
         "consistent with a possible floor effect. The infrastructure was "
         "judged sound and scaled up for Run 4."),
        ("h2", "Run 4: the fully powered run"),
        ("p",
         "Same configuration as Run 3, scaled to 100 games per condition "
         "per band, 1,600 games total. This is the project's primary "
         "dataset and the source of most of the numbers in Chapter 5."),
        ("h2", "Run 5: paired retest at the two weakest bands"),
        ("p",
         "Run 4 left Elo 600 and Elo 1000 short of significance under the "
         "unpaired test. Run 5 retested those two bands with a paired "
         "protocol borrowed from standard engine-testing practice (the "
         "convention used by fishtest, TCEC, and cutechess): 40 opening "
         "positions, each played once as White and once as Black, so a "
         "Wilcoxon signed-rank test can compare matched pairs instead of "
         "two independent samples. This resolved both bands."),
        ("h2", "Run 6: adaptive risk schedule, in progress"),
        ("p",
         f"Tests whether letting the risk-factor dial vary by Elo band "
         f"(more risk-seeking against weak opponents, more risk-averse "
         f"against strong ones) changes the shape of the advantage curve, "
         f"using the Run 5 paired protocol at all 8 bands. As of this "
         f"report it is {DATA['run6_completion']['pct_complete']}% "
         f"complete after a system crash halted it (Section 5.5)."),
        ("h2", "Statistical standards"),
        ("p",
         "The primary outcome is moves to win, not win rate: both engines "
         "win close to every game against maia3, so win rate has little "
         "room to discriminate, while moves to win is a continuous, "
         "sensitive measure of applied pressure. Unpaired comparisons use "
         "the Mann-Whitney U test with Cliff's delta as effect size. "
         "Paired comparisons, from Run 5 onward, use the Wilcoxon "
         "signed-rank test with rank-biserial correlation. Multiple "
         "comparisons across Elo bands use Holm-Bonferroni correction. "
         "From Sweep 2 onward, predictions were sealed in writing before "
         "results were seen."),
        ("h2", "Local verification campaign"),
        ("p",
         "Between Run 2 and Run 3, an audit re-derived every assumption "
         "behind the engine's design using saved decision logs, "
         "independently re-run Stockfish and maia3 calls, and a second "
         "pass that recomputed every headline number from scratch. All 15 "
         "independently recomputed figures matched the originals. On Run "
         "2 data, with the reply-pruning threshold still at its original "
         "2% setting, maia3's prediction coverage (the fraction of an "
         "opponent's actual replies that fall inside the engine's pruned "
         "candidate set) rose from about 88% at Elo 600 to about 97% at "
         "Elo 2000, a real, measured gradient. Chapter 7 reports the same "
         "measurement recomputed on Run 4, after the threshold was raised "
         "to 5%, which prunes more aggressively and so shows lower "
         "absolute coverage at every band, the same rising shape. The "
         "leaf-evaluation search budget was found to be over-provisioned "
         "by roughly an order of magnitude relative to what decisions "
         "actually require."),
    ]


def results():
    r4 = DATA["speed_and_effect_size"]["run4"]
    r5 = DATA["speed_and_effect_size"]["run5"]
    out = [
        ("p",
         "This chapter covers each hypothesis in turn, then how often a "
         "played trap actually works, and closes with the incomplete "
         "status of Run 6. Figure 5.1 shows why win rate is not the "
         "primary outcome here: both engines win 95% or higher at every "
         "band in Run 4, leaving moves to win as the only measure with "
         "real room to discriminate between them."),
        ("figure", "win_rate_run4.png",
         "Win rate by Elo band, Run 4. Both engines win nearly every "
         "game, which is why moves to win, not win rate, is the primary "
         "metric."),
        ("h2", "5.1  H1: the win-speed advantage"),
        ("p",
         f"In Run 4, CogniMax won in fewer moves than the control at all "
         f"8 Elo bands, reaching significance at 6 of them (Figure 5.2). "
         f"The effect "
         f"grows with Elo: Cliff's delta rises from a negligible "
         f"{r4['speed_tests'][0]['cliffs_delta']:.2f} at Elo 600 (below "
         f"the 0.147 small-effect threshold used in Appendix A) to a "
         f"large {r4['speed_tests'][-1]['cliffs_delta']:.2f} at Elo 2000 "
         f"(Figure 5.3), the reverse of the shape the original hypothesis "
         f"predicted."),
        ("figure", "moves_to_win_run4.png",
         "Median moves to win, CogniMax versus control, Run 4. Stars mark "
         "the statistically significant bands."),
        ("figure", "cliffs_delta_run4.png",
         "Effect size by Elo band, Run 4. Blue bars are statistically "
         "significant; the advantage grows with opponent strength."),
        ("p",
         "Run 5 retested the two bands that fell short in Run 4 using the "
         "paired protocol from Chapter 4. Both reached significance: Elo "
         "600 at p = 0.0026 (Holm-corrected p = 0.0026, rank-biserial "
         "r = -0.376), Elo 1000 at p = 0.0001 (Holm-corrected p = 0.0002, "
         "r = -0.479). A Kaplan-Meier survival analysis at Elo 1000, which "
         "scores every game rather than only wins, independently "
         "confirmed the result (log-rank p = 0.0001; survival curves for "
         "all 8 bands are in Figure 5.5). H1 is now supported "
         "at all 8 bands tested, shown together in Figure 5.4: 6 bands "
         "from Run 4 directly, and Elo 600 and 1000 from Run 5's paired "
         "retest."),
        ("figure", "h1_all_bands_final.png",
         "The complete H1 result: all 8 bands, each significant, using "
         "whichever test actually applies to that band."),
        ("figure", "reused_km_curves.png",
         "Kaplan-Meier survival curves by Elo band, Run 4: probability "
         "the engine has not yet won, by move number."),
        ("h2", "5.2  H2: exploitative pressure versus Elo"),
        ("p",
         "H2 predicted that CogniMax's exploitation of the opponent "
         "scales inversely with opponent strength: weaker opponents get "
         "exploited more. The primary measure is continuous, the mean "
         "predicted blunder probability of the move CogniMax actually "
         "chooses, averaged across every decision, not only the ones "
         "flagged as traps. A secondary measure, the trap rate per 100 "
         "decisions, is reported alongside it because a weak opponent "
         "can blunder against an ordinary safe move too, which the trap "
         "count alone would miss."),
        ("p",
         f"The primary measure does not support H2, and moves the wrong "
         f"way. Across 18,195 decisions, the mean predicted blunder "
         f"probability of the chosen move rises slightly with Elo rather "
         f"than falling "
         f"(rho = {r4['trend_tests']['h2_predicted_error_vs_elo']['spearman_rho']:.3f}, "
         f"p < 0.0001), from 27% at Elo 600 to 38% at Elo 2000 "
         f"(Figure 5.6). The "
         f"effect is small (rho under 0.1) but the sample is large enough "
         f"to rule out noise as the explanation."),
        ("figure", "h2_primary_trend.png",
         "H2's primary measure: mean predicted blunder probability of "
         "CogniMax's chosen move, by Elo band, Run 4."),
        ("p",
         f"The secondary measure agrees that H2 is not supported, for a "
         f"different reason: trap usage is simply flat, not falling "
         f"(rho = {r4['trend_tests']['h2_trap_rate_vs_elo']['spearman_rho']:.3f}, "
         f"p = {r4['trend_tests']['h2_trap_rate_vs_elo']['p_value']:.3f}, "
         f"n = 20,361), as Figure 5.7 shows. Section 5.4 explains why "
         f"this is not actually surprising."),
        ("figure", "h2_trend.png",
         "H2's secondary measure: trap rate versus Elo, Run 4. No real "
         "trend."),
        ("h2", "5.3  H3: does trap success decline with opponent strength?"),
        ("p",
         "H3 predicted that when CogniMax plays a trap, the opponent is "
         "less likely to fall for the specific anticipated reply as "
         "opponent strength rises, the same logic behind H2: stronger "
         "players should be harder to catch. The test is a Spearman "
         "trend between opponent Elo and whether each played trap hit "
         "its anticipated reply, run on all 363 individual trap events "
         "from Run 4 rather than on 8 band averages, which would be "
         "underpowered."),
        ("p",
         f"The trend is not there. Strict success "
         f"(rho = {r4['trend_tests']['h3_anticipated_error_vs_elo']['spearman_rho']:.3f}, "
         f"p = {r4['trend_tests']['h3_anticipated_error_vs_elo']['p_value']:.3f}) "
         f"and the broader any-reply measure "
         f"(rho = {r4['trend_tests']['h3_any_error_vs_elo']['spearman_rho']:.3f}, "
         f"p = {r4['trend_tests']['h3_any_error_vs_elo']['p_value']:.3f}) "
         f"both show no statistically significant relationship with Elo. "
         f"The trap success chart in Section 5.4 shows the same data "
         f"broken out by band: strict success moves between 23% and 54% with no "
         f"consistent direction as Elo rises. H3 is not supported."),
        ("p",
         f"A related but distinct quantity is easy to mistake for support "
         f"of H3 if read on its own: restricted to the same 363 "
         f"trap-played decisions, the blunder probability CogniMax's own "
         f"search attached to the anticipated reply at the moment it "
         f"chose to play the trap falls from a mean of 78% at Elo 600 to "
         f"63% at Elo 1800 and 2000 (Spearman "
         f"rho = {r4['trend_tests']['h3_predicted_error_vs_elo']['spearman_rho']:.2f}, "
         f"p = {r4['trend_tests']['h3_predicted_error_vs_elo']['p_value']:.4f}). "
         f"That figure is a belief recorded before the move was played, "
         f"not a measurement of what the opponent then did; it is the "
         f"same threshold a candidate has to clear against the safe "
         f"alternative to be classified and played as a trap at all "
         f"(Chapter 3)."),
        ("p",
         "A model can reasonably demand less certainty at higher Elo "
         "without the traps that clear that lower bar landing any less "
         "often once played, and the outcome data confirms that is what "
         "happens here: strict and any-reply success stay flat against "
         "Elo. Figure 5.8 plots both quantities on the same axis so the "
         "divergence is visible directly. The declining-confidence trend "
         "is real and describes how CogniMax calibrates its own "
         "risk-taking across bands; it is not a second measurement of "
         "H3, and it does not change the verdict above."),
        ("figure", "h3_confidence_vs_success.png",
         "H3's confidence-versus-outcome comparison, Run 4: the engine's "
         "own pre-move confidence declines with Elo (blue); whether the "
         "trap actually lands does not (red)."),
        ("h2", "5.4  How often a played trap actually works"),
        ("p",
         "A trap succeeds two ways: strictly, if the opponent's reply "
         "matches the specific move CogniMax anticipated, or broadly, if "
         "the reply is any move worse than the safe alternative would "
         "have been. Computed directly from the logged game data for "
         "Run 4's 363 played traps, strict success averages 37% (23% to "
         "54% by Elo band) and broad success averages 60% (45% to 75% by "
         "band), broken out by Elo band in Figure 5.9. Traps succeed at "
         "a real, substantial rate."),
        ("figure", "trap_success_rate.png",
         "Trap success rate by Elo band, Run 4: the exact anticipated "
         "reply, and any reply worse than playing safe."),
        ("p",
         "The breakdown by band (grey bars for the any-reply measure, "
         "blue bars for the stricter exact-reply measure) shows the same "
         "pattern at every Elo level: neither measure shows the decline "
         "with Elo that H3 predicted."),
        ("p",
         "The remaining share of traps, roughly 40% by the any-reply "
         "measure, genuinely do not pay off in the move immediately "
         "following. CogniMax still wins the large majority of these "
         "games, because every move it plays, not only the ones flagged "
         "as traps, is chosen to maximize expected outcome against the "
         "predicted opponent, and the tie-break rule from Run 3 "
         "reinforces this by preferring whichever near-equal candidate "
         "the opponent is more likely to misplay later. Induced opponent "
         "errors, moves that lose at least 0.10 win-expectation, were "
         "measurably higher under CogniMax than under the control at "
         "every Elo band in Run 4, as Figure 5.10 shows. Discrete trap "
         "conversions and this steady background pressure are "
         "complementary explanations, not competing ones."),
        ("figure", "reused_induced_errors.png",
         "Induced opponent error rate, CogniMax versus control, by Elo "
         "band."),
        ("p",
         "A logged example from Run 4 shows what a trap that does not "
         "hit its exact anticipated line looks like, and why it can "
         "still count as a success by the any-reply measure. To keep the "
         "chess notation out of the way, call CogniMax's trap move A. "
         "The engine's own search had predicted four different possible "
         "replies to A, each with its own probability and its own value "
         "to CogniMax if it happened: reply B (41% likely), reply C (32% "
         "likely), reply D (16% likely, and actually the single best "
         "outcome for CogniMax of the four), and a safe reply E (12% "
         "likely, the only one of the four that was good for the "
         "opponent). The engine's own written summary of the trap names "
         "only the single most likely branch, B, and the follow-up moves "
         "it expected after that. That specific follow-up never "
         "happened. The opponent played D instead, not the branch the "
         "summary described, so this decision does not count under the "
         "strict, exact-line measure. But D was still one of the three "
         "branches that were bad for the opponent, so it does count as a "
         "success under the any-reply measure. CogniMax won this game "
         "anyway, by checkmate 14 moves later: a typical winning length "
         "for this Elo band in Run 4, and faster than the control's "
         "typical length. Move A's stated confidence had already "
         "combined all four predicted branches weighted by their "
         "probability, not a bet on any single one, which is exactly why "
         "the outcome still counted as a success even though the "
         "specific written-out plan did not happen."),
        ("h2", "5.5  Run 6 status: in progress"),
        ("p",
         f"Run 6 stands at {DATA['run6_completion']['total_done']} of "
         f"{DATA['run6_completion']['total_target']} planned games "
         f"({DATA['run6_completion']['pct_complete']}% complete), broken "
         f"down by band in Figure 5.11: Elo "
         f"600 through 1200 finished, Elo 1400 nearly finished (98%), Elo "
         f"1600 barely started (3%), and Elo 1800 and 2000 not started at "
         f"all, after a system out-of-memory crash. No conclusion is "
         f"drawn from Run 6 here."),
        ("figure", "run6_completion_status.png",
         "Run 6 completion by Elo band. In progress, not a result."),
    ]
    return out


def cost_chapter():
    r1, r4, r5, r6 = _think("run1"), _think("run4"), _think("run5"), _think("run6")
    ratio4 = r4["median_ms"] / r4["baseline_median_ms"]
    ratio5 = r5["median_ms"] / r5["baseline_median_ms"]
    ratio6 = r6["median_ms"] / r6["baseline_median_ms"]
    return [
        ("p",
         "This chapter reports how long CogniMax takes to choose a move, "
         "both against the Stockfish control it is measured against and "
         "across the project's own history, and keeps the cost trend "
         "visually and textually separate from the trend that actually "
         "improved. The genuine improvement across the project is in "
         "outcome quality (Chapter 5), not raw speed."),
        ("h2", "6.1  CogniMax versus its Stockfish control"),
        ("p",
         f"The comparison that matters for interpreting the results is "
         f"not CogniMax against itself over time, but CogniMax against "
         f"the control it is actually measured against in every run. The "
         f"Stockfish control moves in {r4['baseline_median_ms']:.0f} "
         f"milliseconds at the median in Run 4, {r5['baseline_median_ms']:.0f} "
         f"in Run 5, and {r6['baseline_median_ms']:.0f} in Run 6. CogniMax "
         f"takes {ratio4:.0f} times longer in Run 4, {ratio5:.0f} times "
         f"longer in Run 5, and {ratio6:.0f} times longer in Run 6 "
         f"(Figure 6.1), a gap "
         f"of roughly two and a half to three orders of magnitude, "
         f"consistent with an internal engineering estimate of 500 to "
         f"1000 times."),
        ("p",
         "The gap is structural, not accidental. Stockfish's own search "
         "uses alpha-beta pruning: branches get cut the moment they "
         "cannot affect the root decision, so adding search depth scales "
         "gently. SCES has no equivalent cut. It is a full expectimax "
         "enumeration: at a typical branching factor, one move decision "
         "runs roughly 30 depth-8 Stockfish searches, 60 node-capped leaf "
         "evaluations, and up to 8 maia3 forward passes, none of which can be "
         "pruned early because every branch is needed to compute the "
         "expected value. This is why the risk-factor sweep in Chapter 3 "
         "and the depth experiment in Section 6.3 both cost so much more "
         "than a small parameter change would in a conventional engine."),
        ("figure", "engine_speed_comparison.png",
         "Median think time per move, CogniMax versus its Stockfish "
         "control and the maia3 opponent, log scale, by run."),
        ("h2", "6.2  Think time across the project"),
        ("p",
         f"Restricting the comparison to CogniMax's own decisions across "
         f"runs gives a median think time of {r1['median_ms']/1000:.1f} "
         f"seconds per move in Run 1 (10 June), rising to "
         f"{r4['median_ms']/1000:.1f} seconds by Run 4 (15 June) and "
         f"{r5['median_ms']/1000:.1f} seconds in Run 5 (28 June), before "
         f"settling to {r6['median_ms']/1000:.1f} seconds in the "
         f"incomplete Run 6 (Figure 6.2, left). The largest jump is "
         f"between Run 3 and Run 4, "
         f"where the current trap-search machinery went into full "
         f"effect, while the right panel of Figure 6.2 shows outcome "
         f"quality improving on a separate track from this cost trend."),
        ("p",
         "Not all of that rise is explained by search changes alone. "
         "The two hyperparameter sweeps measured this exact default "
         "configuration at 7 to 8 seconds per move. Run 5, running the "
         "identical configuration with nothing changed, measured 15 to "
         "25 seconds per move, roughly two to three times slower. Since "
         "the configuration did not change, something other than the "
         "algorithm accounts for part of that gap. Engineering analysis "
         "attributes this to parallelism. Run 5 and Run 6 are confirmed "
         "to have run 12 games simultaneously; how many games the two "
         "sweeps ran at once was not logged and cannot be confirmed "
         "after the fact, but if it was fewer, that would matter, "
         "because the human-behavior model runs behind a "
         "single lock shared across every parallel game, while the "
         "evaluation engine does not share that restriction. Under "
         "heavier concurrent load, a game could simply wait longer for "
         "its turn at that lock, which would show up as a slower "
         "measured time per move without the engine doing any more "
         "actual computation. This has not been measured directly, so "
         "how much of the gap is genuine added work versus queueing "
         "delay under load remains open (Chapter 9)."),
        ("figure", "cost_vs_quality.png",
         "Left: computational cost by run, showing both the typical move "
         "and the slowest 5% of moves (the tail that matters for total "
         "run time). Right: outcome quality (mean Cliff's delta) by run. "
         "Two distinct trends, not one."),
        ("h2", "6.3  Cost by hyperparameter configuration"),
        ("p",
         "The two sweeps measured seconds per move directly for every "
         "tested configuration. Reading that data straight from its "
         "source CSVs, and shown by configuration in Figure 6.3, search "
         "depth is by far the most expensive "
         "single dial: raising it from 3 to 5 plies increased cost from "
         "about 8 seconds to 49 to 78 seconds per move, for a benefit "
         "both sweeps judged not worth the cost. Other parameters, such "
         "as candidate-pool size and the reply-pruning threshold, could "
         "be tuned toward cheaper settings with little to no effect on "
         "outcomes."),
        ("figure", "sweep_cost_by_config_corrected.png",
         "Engine think time by hyperparameter configuration, Sweep 1 and "
         "Sweep 2, read directly from source data."),
    ]


def discussion():
    return [
        ("p",
         "The most surprising result across every run that tested the "
         "full Elo range is that CogniMax's speed advantage grows with "
         "opponent strength instead of shrinking. Two explanations are "
         "consistent with the data."),
        ("h2", "The pressure explanation"),
        ("p",
         "A very weak opponent blunders against almost any reasonable "
         "move, so a plain Stockfish control already wins quickly without "
         "needing to be clever, leaving little room for CogniMax to add "
         "value. A strong opponent only errs under genuine pressure, and "
         "applying pressure toward a specific opponent's weaknesses is "
         "exactly what an expected-value search is built to do. Under "
         "this account, the advantage grows with Elo because there is "
         "more real exploitable structure in a stronger player's "
         "mistakes."),
        ("h2", "The coverage-confound explanation"),
        ("p",
         "maia3's prediction coverage, the share of a simulated "
         "opponent's actual replies that fall inside the pruned candidate "
         "set SCES reasons over, rises with Elo in Run 4 from about 76.5% "
         "at Elo 600 to about 89.8% at Elo 2000, because stronger play is "
         "more "
         "concentrated than weak play. At Elo 600, close to a quarter of "
         "the opponent's real replies are moves the search never "
         "considered. Under this account, the curve reflects predictor "
         "accuracy, not human psychology becoming more exploitable at "
         "higher skill."),
        ("p",
         "Both explanations fit the data and are not mutually exclusive. "
         "Figure 7.1 stacks the two trends on the same Elo axis: a "
         "Spearman correlation between per-band coverage and per-band "
         "effect size is strong and positive (rho = 0.69), just short of "
         "conventional significance at only 8 data points (p = 0.058). "
         "With eight bands the test has little power either way, so this "
         "is suggestive rather than conclusive, but it leans toward the "
         "coverage-confound story explaining a real share of the pattern, "
         "not toward dismissing it. Chapter 9's coverage-controlled test "
         "is designed to separate the two properly."),
        ("figure", "coverage_vs_advantage.png",
         "Both trends by Elo band, stacked on the same axis: predictor "
         "coverage on top, win-speed advantage below. They rise loosely "
         "together but not tightly enough to prove a link."),
    ]


def limitations():
    acc = DATA["accuracy_caveat"]
    return [
        ("p",
         "The most important limitation is structural (see the second "
         "item below) and applies to every result in this report. The "
         "rest are narrower."),
        ("h2", "The accuracy metric is unreliable"),
        ("p",
         f"engine_accuracy applies the chess.com formula [6] to centipawn-loss "
         f"values from a shallow, 10,000-node quick evaluation, not the "
         f"deep search the formula assumes. In Run 4 this produces an "
         f"average engine centipawn loss of {acc['engine_acpl_mean']}, "
         f"far too high to be consistent with an engine that wins nearly "
         f"every game at depth 8. The resulting accuracy scores (mean "
         f"{acc['engine_accuracy_mean']} of 100) reflect evaluation noise, "
         f"not move quality, and are not cited elsewhere in this report; "
         f"the underlying centipawn-loss data is in Figure 8.1, shown for "
         f"completeness only."),
        ("p",
         f"A Mann-Whitney test comparing baseline and CogniMax on "
         f"engine_acpl and opponent_acpl, separately at each of the 8 "
         f"Elo bands in Run 4 (16 comparisons in total), found only "
         f"{DATA['acpl_comparison_run4']['n_significant']} of those 16 "
         f"statistically significant (p < 0.05), with no consistent "
         f"direction. For most bands, the two engines are statistically "
         f"indistinguishable on this metric, consistent with the "
         f"evaluation noise described above."),
        ("h2", "Predictor and opponent are the same model"),
        ("p",
         "In every game reported here, maia3 predicts the opponent's "
         "moves and also generates them. When the opponent's policy is "
         "known exactly, an expectimax search that maximizes expected "
         "outcome against that policy is close to optimal against it, "
         "regardless of whether human blunder prediction is a meaningful "
         "concept. Standard minimax, which assumes a perfect opponent, is "
         "mathematically guaranteed to be suboptimal against any known, "
         "non-perfect opponent. Chapter 5's results demonstrate that "
         "expectimax beats minimax against a known, non-perfect, "
         "stochastic opponent. That is a real result, but a weaker claim "
         "than predicting human blunders improves win rate against real "
         "people, and this report does not claim the stronger version. "
         "Chapter 9's experiments exist to test it by separating "
         "predictor from opponent."),
        ("h2", "Other limitations"),
        ("bullet", "The Elo-advantage curve may partly reflect predictor "
                    "coverage rather than psychology (Chapter 7)."),
        ("bullet", "Moves to win compares only games that were won. Win "
                    "rates were closely matched in Run 4 (both engines at "
                    "95% or higher), which limits the concern, and the "
                    "Kaplan-Meier check in Run 5 is robust to it since it "
                    "scores every game."),
        ("bullet", "Run 4's main batch drew games from a large, uncurated "
                    "pool of openings rather than a fixed, "
                    "tactically-screened set (a curated 15-opening suite "
                    "was used only in the smaller, separate lambda sweep, "
                    "not the primary 1,600-game comparison). If that "
                    "uncurated pool skewed toward quiet positions, "
                    "CogniMax had less to exploit at every band, which "
                    "may partly explain why Elo 600 and 1000 were the "
                    "weakest bands. Run 8 (Chapter 9) tests this directly "
                    "with an opening set chosen for tactical complexity."),
        ("figure", "reused_accuracy_acpl.png",
         "Engine and opponent centipawn loss by Elo band, Run 4. Shown "
         "for completeness; see the accuracy caveat above."),
    ]


def future_work():
    return [
        ("p",
         "The items below are ordered by priority. The first three break "
         "the predictor-opponent identity from Chapter 8, the project's "
         "most important open problem."),
        ("h2", "Breaking the circularity"),
        ("bullet", "X0, Stockfish Skill Level as opponent: replaces maia3 "
                    "as the opponent with calibrated random mistakes "
                    "rather than human patterns. If CogniMax's advantage "
                    "shrinks against this opponent, the effect is specific "
                    "to human-like errors."),
        ("bullet", "X1, predictor ablation (highest priority): a five-arm "
                    "comparison separating how much of the advantage comes "
                    "from expectimax search itself versus from maia3 "
                    "specifically, including an arm using a uniform "
                    "distribution as a deliberately uninformative "
                    "predictor."),
        ("bullet", "X2, cross-model generalization: keeps maia3-5m as "
                    "predictor but swaps the opponent for a larger, "
                    "separately trained maia3 variant."),
        ("bullet", "X6, Leela Chess Zero as opponent: a self-play trained, "
                    "Monte Carlo tree search engine with a genuinely "
                    "different architecture from both maia3 and Stockfish."),
        ("bullet", "X7, retrospective evaluation against real Lichess "
                    "games: the only planned test against real human "
                    "opponents rather than a simulation of one, and needs "
                    "no new games to be played."),
        ("h2", "Plan to increase speed"),
        ("p",
         "Separate from the scientific roadmap, an engineering analysis "
         "lays out a phased plan to cut CogniMax's per-move cost without "
         "changing which moves it plays. Changes with no risk to the "
         "research findings are staged first; changes that could alter "
         "move selection are gated behind their own fidelity checks "
         "before they are allowed near "
         "a real game."),
        ("h3", "Phase 0: fix the infrastructure, no quality risk"),
        ("bullet", "Give each parallel game its own instance of the "
                    "human-behavior model instead of sharing one behind a "
                    "lock. This is a pure engineering change, expected to "
                    "produce bit-for-bit identical move choices, "
                    "verifiable by replaying decisions against the "
                    "current single-instance engine on a fixed seed."),
        ("bullet", "Re-measure think time per move under the same "
                    "parallelism Run 5 and Run 6 actually used, once the "
                    "lock is removed, to establish how much of the "
                    "Chapter 6 gap it explains before touching anything "
                    "else."),
        ("h3", "Phase 1: a properly powered parameter sweep"),
        ("p",
         "Two settings showed a simultaneous speedup and an equal-or-"
         "better moves-to-win in Sweep 2, but only at 10 to 15 games per "
         "arm, well below the sample size needed to trust a result "
         "(Chapter 4). Both need to be retested at power before being "
         "adopted: raising the reply-pruning threshold from 5% to 8% cut "
         "measured cost by about 27% with a better, not worse, median "
         "moves-to-win in the unpowered data; narrowing the provocative-"
         "candidate count from 4 to 2 cut cost by about 21%, also with a "
         "better unpowered median. A sweep testing these, and a "
         "third, untested option (lowering how many replies are "
         "requested from the human-behavior model before pruning), would "
         "report moves-to-win, trap rate, and induced-error rate "
         "alongside seconds per move, since a change that saves time but "
         "quietly degrades any of the actual research metrics has not "
         "preserved the point of the experiment."),
        ("h3", "Phase 2: node-cap the inner search, with a fidelity check first"),
        ("p",
         "The single most repeated expensive step in one move decision "
         "is the inner follow-up search, which runs roughly 45 times per "
         "move (Section 6.1) at a fixed search depth rather than a fixed "
         "node budget. Capping it by node count instead, the way the "
         "leaf evaluation already is, is the largest untested lever, but "
         "it changes which follow-up move the engine believes is best at "
         "that step, so it needs its own accuracy check against a deeper "
         "reference search on real positions before it is trusted in a "
         "live game, not just an assumption that it is safe."),
        ("h3", "Phase 3: restructure parallelism"),
        ("p",
         "Running the 8 root candidates within a single move concurrently, "
         "and considering process-level rather than thread-level "
         "parallelism between games, are larger implementation changes "
         "held for last. Both are expected to preserve move selection "
         "exactly if implemented as pure concurrency, but both increase "
         "memory pressure and would need the number of simultaneous "
         "games reduced to avoid repeating the crash that stalled Run 6."),
        ("p",
         "None of the three phases has been implemented yet."),
        ("h2", "Completing Runs 6 through 8"),
        ("p",
         "Run 6 needs to be resumed before its adaptive risk schedule "
         "result can be reported with confidence. Run 7 would extend "
         "testing to Elo 2200 through 2600 to see whether the advantage "
         "curve keeps rising past Elo 2000 or plateaus. Run 8 would rerun "
         "a subset of bands with a curated, tactically rich opening set "
         "to test whether opening choice suppressed the low-Elo effect in "
         "Run 4."),
    ]


def conclusion():
    return [
        ("p",
         "Across six runs and two sweeps, CogniMax has beaten a "
         "matched-depth Stockfish control in fewer moves at every Elo "
         "band tested, and the advantage grows rather than shrinks with "
         "opponent strength. That is a real, repeatedly measured result."),
        ("p",
         "It is also narrower than predicting human blunders improves "
         "win rate against real people. Because the same model predicts "
         "and generates the opponent's moves in every game so far, what "
         "has been shown is that expectimax beats minimax against a "
         "known, non-perfect, stochastic opponent, a real result but a "
         "weaker one than the project's original hypothesis. Whether the "
         "advantage survives an opponent the predictor was not built "
         "from, and whether it holds against real human players, are open "
         "questions with a concrete experimental plan (Chapter 9) not yet "
         "run."),
        ("p",
         "CogniMax reliably beats an equally resourced conventional "
         "engine against a specific simulated opponent, and the size of "
         "that advantage grows with opponent strength in a way the "
         "project did not predict. The next phase is not a larger version "
         "of the same experiment. It is finding out whether the result "
         "survives once the predictor and the opponent are no longer the "
         "same model."),
    ]


GLOSSARY = [
    ("SCES", "Skill-Conditioned Exploitative Search, CogniMax's expectimax "
     "algorithm that uses maia3's predicted reply distribution instead of "
     "assuming a perfect opponent."),
    ("Trap", "A move that gives up objective evaluation but has higher "
     "expected value if the opponent errs."),
    ("Lambda (risk factor)", "A dial controlling how much certainty the "
     "engine needs before playing a trap. Negative values demand near "
     "certainty; positive values will gamble."),
    ("Moves to win", "The primary outcome metric: moves needed to win a "
     "game, compared only across games that were won."),
    ("Cliff's delta", "A scale-free effect-size statistic. 0 means no "
     "difference; conventionally 0.147 is small, 0.33 medium, 0.474 large."),
    ("Wilcoxon signed-rank test", "The paired counterpart to Mann-Whitney U, "
     "used from Run 5 onward when both engines play identical openings."),
    ("Induced error", "An opponent move that loses at least 0.10 "
     "win-expectation on the engine's own [0,1] evaluation scale."),
    ("maia3", "The neural network CogniMax uses as both its opponent-reply "
     "predictor and, in every run so far, the simulated opponent itself."),
]

REFERENCES = [
    ("McIlroy-Young, R., Sen, S., Kleinberg, J., and Anderson, A. (2020). "
     "Aligning Superhuman AI with Human Behavior: Chess as a Model System. "
     "Proceedings of the 26th ACM SIGKDD International Conference on "
     "Knowledge Discovery and Data Mining (KDD 2020).",
     "https://arxiv.org/abs/2006.01855"),
    ("CSSLab. Chessformer: A Unified Architecture for Chess Modeling "
     "(the maia3 model family). International Conference on Learning "
     "Representations (ICLR 2026). arXiv:2605.19091.",
     "https://arxiv.org/abs/2605.19091"),
    ("Tang, Z., Jiao, D., McIlroy-Young, R., Kleinberg, J., Sen, S., and "
     "Anderson, A. (2024). Maia-2: A Unified Model for Human-AI Alignment "
     "in Chess. Advances in Neural Information Processing Systems "
     "(NeurIPS 2024). MIT-licensed implementation used as a fallback "
     "predictor if maia3's undocumented internals change.",
     "https://arxiv.org/abs/2409.20553"),
    ("Ganzfried, S. and Sandholm, T. (2015). Safe Opponent Exploitation. "
     "ACM Transactions on Economics and Computation (TEAC), 3(2).",
     "https://dl.acm.org/doi/abs/10.1145/2716322"),
    ("Salamone, L. (2024). antimaia, an expected-value chess engine built "
     "to play against Maia.",
     "https://blog.lukesalamone.com/posts/best-antimaia-games/"),
    ("Lichess accuracy methodology (the same formula CogniMax's logging "
     "pipeline implements): accuracy equals 103.1668 times e to the "
     "power of negative 0.04354 times average centipawn loss, minus "
     "3.1669, clamped to 0 to 100.",
     "https://lichess.org/page/accuracy"),
    ("Stockfish Chess Engine, version 18.",
     "https://stockfishchess.org/"),
    ("python-chess, the board representation and legal-move library "
     "CogniMax's game loop is built on.",
     "https://python-chess.readthedocs.io/"),
]
