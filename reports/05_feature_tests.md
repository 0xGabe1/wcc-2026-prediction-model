# Feature tests: does each candidate improve on the FIDE-rating baseline?

Train 2016–2023, test 2024+. `improvement_x1000` = baseline log loss minus feature-model log loss on the test years, ×1000 (positive = better), with a 95% interval. `coef_per_sd`: edge features shift White's edge, draw features widen (+) or narrow (−) the draw band.


## elite (both 2600+): 14,150 train games, 4,846 test games

Baseline params: [0.367, 0.828, 0.489, 0.151]

| feature              | part | coef_per_sd | improvement_x1000 | ci_low_x1000 | ci_high_x1000 | helps |
|----------------------|------|-------------|-------------------|--------------|---------------|-------|
| draw_draw_24m        | draw | 0.1716      | 14.479            | 9.349        | 19.61         | true  |
| draw_draw_colour_24m | draw | 0.1553      | 11.531            | 7.062        | 16.0          | true  |
| edge_age             | edge | -0.1109     | 3.122             | 1.395        | 4.849         | true  |
| edge_young           | edge | 0.0786      | 2.806             | 1.33         | 4.283         | true  |
| edge_blitz_diff      | edge | 0.0673      | 0.796             | 0.085        | 1.508         | true  |
| draw_mean_age        | draw | 0.0132      | 0.698             | 0.302        | 1.094         | true  |
| edge_idle_months     | edge | -0.0533     | 0.53              | -0.024       | 1.085         | false |
| edge_rapid_diff      | edge | 0.0429      | 0.309             | -0.107       | 0.726         | false |
| draw_match_abs_lead  | draw | -0.02       | 0.308             | -0.429       | 1.045         | false |
| edge_form_colour_24m | edge | 0.0231      | 0.194             | -0.154       | 0.541         | false |
| edge_games_3m        | edge | 0.0151      | 0.192             | -0.025       | 0.409         | false |
| edge_match_lead      | edge | 0.008       | 0.136             | -0.038       | 0.31          | false |
| draw_is_match        | draw | -0.0087     | 0.044             | -0.257       | 0.346         | false |
| edge_form_elite_24m  | edge | -0.0011     | -0.023            | -0.045       | -0.001        | false |
| draw_games_3m        | draw | 0.0013      | -0.039            | -0.074       | -0.004        | false |
| edge_form_3m         | edge | -0.0086     | -0.1              | -0.231       | 0.031         | false |
| edge_form_12m        | edge | -0.0093     | -0.133            | -0.278       | 0.012         | false |
| edge_trend_12m       | edge | -0.0328     | -0.222            | -0.709       | 0.264         | false |
| edge_glicko_diff     | edge | 0.03        | -0.224            | -0.39        | -0.059        | false |
| draw_rep_draw_24m    | draw | 0.0801      | -0.456            | -3.183       | 2.272         | false |

## broad (both 2400+): 124,629 train games, 42,272 test games

Baseline params: [0.3, 0.723, 0.448, 0.111]

| feature              | part | coef_per_sd | improvement_x1000 | ci_low_x1000 | ci_high_x1000 | helps |
|----------------------|------|-------------|-------------------|--------------|---------------|-------|
| draw_draw_24m        | draw | 0.1985      | 17.866            | 16.053       | 19.679        | true  |
| draw_draw_colour_24m | draw | 0.1789      | 14.49             | 12.875       | 16.105        | true  |
| edge_age             | edge | -0.1517     | 4.058             | 3.334        | 4.783         | true  |
| draw_rep_draw_24m    | draw | 0.0671      | 2.873             | 2.153        | 3.592         | true  |
| edge_young           | edge | 0.1296      | 2.66              | 1.997        | 3.323         | true  |
| draw_mean_age        | draw | 0.0601      | 1.481             | 0.987        | 1.975         | true  |
| edge_idle_months     | edge | -0.0668     | 1.114             | 0.838        | 1.389         | true  |
| edge_games_3m        | edge | 0.0641      | 0.825             | 0.502        | 1.148         | true  |
| edge_form_colour_24m | edge | 0.0312      | 0.568             | 0.41         | 0.725         | true  |
| edge_form_12m        | edge | 0.0144      | 0.2               | 0.127        | 0.273         | true  |
| edge_blitz_diff      | edge | 0.0335      | 0.153             | 0.058        | 0.248         | true  |
| draw_match_abs_lead  | draw | -0.0029     | 0.065             | 0.029        | 0.101         | true  |
| edge_form_3m         | edge | 0.0057      | 0.036             | 0.007        | 0.065         | true  |
| edge_glicko_diff     | edge | -0.0852     | 0.015             | -0.142       | 0.172         | false |
| draw_is_match        | draw | -0.002      | 0.015             | -0.009       | 0.04          | false |
| edge_form_elite_24m  | edge | -0.0007     | 0.005             | 0.001        | 0.009         | true  |
| draw_games_3m        | draw | 0.0         | 0.0               | 0.0          | 0.0           | false |
| edge_rapid_diff      | edge | -0.0233     | -0.017            | -0.076       | 0.041         | false |
| edge_trend_12m       | edge | -0.0174     | -0.058            | -0.155       | 0.039         | false |
| edge_match_lead      | edge | -0.0064     | -0.072            | -0.121       | -0.023        | false |

## Combined model: every feature that helped on the broad set

Edge: ['edge_age', 'edge_young', 'edge_idle_months', 'edge_games_3m', 'edge_form_colour_24m', 'edge_form_12m', 'edge_blitz_diff', 'edge_form_3m', 'edge_form_elite_24m']  
Draw: ['draw_draw_24m', 'draw_draw_colour_24m', 'draw_rep_draw_24m', 'draw_mean_age', 'draw_match_abs_lead']

- **elite (both 2600+)**: improvement ×1000 = 18.985 (95% 13.449 to 24.52); coefficients {'edge_age': -0.1009, 'edge_young': 0.0302, 'edge_idle_months': -0.0458, 'edge_games_3m': -0.0181, 'edge_form_colour_24m': 0.0143, 'edge_form_12m': -0.042, 'edge_blitz_diff': 0.0617, 'edge_form_3m': -0.0054, 'edge_form_elite_24m': 0.0003, 'draw_draw_24m': 0.1328, 'draw_draw_colour_24m': 0.0363, 'draw_rep_draw_24m': 0.026, 'draw_mean_age': -0.0086, 'draw_match_abs_lead': -0.0154}
- **broad (both 2400+)**: improvement ×1000 = 24.612 (95% 22.571 to 26.652); coefficients {'edge_age': -0.1428, 'edge_young': 0.0678, 'edge_idle_months': -0.0419, 'edge_games_3m': 0.0209, 'edge_form_colour_24m': 0.0009, 'edge_form_12m': -0.0345, 'edge_blitz_diff': 0.0943, 'edge_form_3m': -0.0086, 'edge_form_elite_24m': 0.0037, 'draw_draw_24m': 0.1636, 'draw_draw_colour_24m': 0.0296, 'draw_rep_draw_24m': 0.0169, 'draw_mean_age': 0.0288, 'draw_match_abs_lead': -0.002}
