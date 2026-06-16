# RISK_FACTOR (entropic risk dial) - offline evidence

3102 real logged decisions; validation gate 1.0000 (rho=0.5 == current engines).
lambda = 4.0*(2*rho-1); EV_lambda = logsumexp(lambda*v, b=p)/lambda.

## By dataset

             moves_changed  traps_per100  mean_blunder_prob  ev_cost_neutral
source rho                                                                  
run2   0.00         0.2208        0.6753             0.2935           0.0001
       0.25         0.2956        0.7792             0.2917           0.0000
       0.50         0.0000        0.9351             0.2903           0.0000
       0.75         0.1927        1.2987             0.2884           0.0001
       1.00         0.2083        1.5065             0.2868           0.0002
sweep2 0.00         0.3152        1.6143             0.2775           0.0004
       0.25         0.4027        1.6992             0.2769           0.0004
       0.50         0.0000        2.0391             0.2747           0.0000
       0.75         0.3016        2.2940             0.2704          -0.0005
       1.00         0.3135        2.6338             0.2675          -0.0005

## sweep2 (current engine) by Elo band

           traps_per100  moves_changed
elo  rho                              
600  0.00        1.2579         0.2893
     0.25        1.2579         0.3522
     0.50        1.2579         0.0000
     0.75        2.5157         0.2956
     1.00        2.5157         0.2956
800  0.00        1.6414         0.3510
     0.25        1.6414         0.4533
     0.50        1.8939         0.0000
     0.75        2.1465         0.3346
     1.00        2.5253         0.3497
1800 0.00        1.7699         0.2080
     0.25        2.2124         0.2611
     0.50        3.0973         0.0000
     0.75        2.6549         0.1903
     1.00        3.0973         0.1991

ev_cost_neutral = risk-neutral EV given up by the dialed choice (the model-priced cost of aggression/caution).
