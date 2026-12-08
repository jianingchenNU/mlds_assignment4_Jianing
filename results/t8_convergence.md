| B | act | default value | best / stop | converged | long value | best / stop | delta |
|---|---|---|---|---|---|---|---|
| 16 | relu | 0.9553 | 55 / 65 | True | 0.9574 | 123 / 125 | +0.0021 |
| 1024 | relu | 0.8726 | 139 / 142 | True | 0.9112 | 430 / 433 | +0.0387 |
| 1024 | sigmoid | 0.7940 | 198 / 200 | False | 0.8857 | 853 / 854 | +0.0917 |
| 173 | relu | 0.9248 | 117 / 119 | True | 0.9503 | 410 / 412 | +0.0255 |

default {'patience': 10, 'min_epochs': 50, 'max_epochs': 200}; long {'patience': 50, 'min_epochs': 50, 'max_epochs': 1000}
