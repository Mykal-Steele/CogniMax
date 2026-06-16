# Trap-threshold experiment - real positions, real maia3, real Stockfish

16 real trap positions x 4 simulated opponent levels x 7 lambda values (448 decisions).

## T2 - the sliding threshold

 lam  play_rate  min_p_played  max_p_not_played  mean_p_played
 -16      0.062         0.972             0.916          0.977
  -8      0.062         0.972             0.916          0.977
  -4      0.062         0.972             0.916          0.977
   0      0.062         0.972             0.916          0.977
   4      0.062         0.972             0.916          0.977
   8      0.156         0.258             0.916          0.661
  16      0.281         0.070             0.916          0.448

## T1 - monotone in lambda: 64/64 (pos x elo) cells have a single switch point

## T3 - opponent-level response: 3/49 cells turned a trap ON when the opponent got stronger (0 expected)

p_mistake = real maia3 probability mass on replies that leave us better than the safe line (Stockfish-valued).
