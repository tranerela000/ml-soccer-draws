# S2 Table G. Validation of the Elo extension used for 2026-27

ClubElo ratings after the last official snapshot (2026-09-01) were extended by sequential Elo updates on league results using K = 15 and a home advantage of 50 points, chosen by minimum mean absolute error on the six 2024-25 snapshots.

The six 2025-26 snapshots are a chronological check and were not used for selection.

Errors are in Elo points against the next official snapshot; the carry-forward column shows the error of holding ratings unchanged.

Cup and continental matches are not used in the extension.


| snapshot | n_teams | MAE_extended | MAE_carry_forward | max_abs_extended | window |
| --- | --- | --- | --- | --- | --- |
| 2024-09-15 | 94 | 0.7015753554841917 | 4.582872340425527 | 15.061089620872965 | 2024-25 (tuning) |
| 2024-10-01 | 94 | 4.235295063503824 | 11.42148936170213 | 13.42615832931915 | 2024-25 (tuning) |
| 2024-10-15 | 94 | 13.047183966475504 | 15.46734042553191 | 36.1200932962106 | 2024-25 (tuning) |
| 2024-11-01 | 94 | 12.891567229553669 | 19.525957446808512 | 41.33853311090547 | 2024-25 (tuning) |
| 2024-11-15 | 94 | 14.431841947224704 | 21.982340425531927 | 54.53107779187667 | 2024-25 (tuning) |
| 2024-12-01 | 94 | 16.547344076480737 | 24.529042553191477 | 67.20601055219231 | 2024-25 (tuning) |
| 2025-09-15 | 96 | 1.5346582285231112 | 6.433333333333326 | 4.054576697954417 | 2025-26 (check) |
| 2025-10-01 | 96 | 2.685857213276724 | 10.167291666666664 | 8.12906284229166 | 2025-26 (check) |
| 2025-10-15 | 96 | 2.756739234558085 | 11.919479166666676 | 9.049109898881625 | 2025-26 (check) |
| 2025-11-01 | 96 | 3.441350417528 | 16.758854166666662 | 11.072533427753342 | 2025-26 (check) |
| 2025-11-15 | 96 | 3.5970192884245784 | 19.360833333333343 | 12.5883516585111 | 2025-26 (check) |
| 2025-12-01 | 96 | 4.360288622920308 | 20.70197916666667 | 14.35907684386234 | 2025-26 (check) |
