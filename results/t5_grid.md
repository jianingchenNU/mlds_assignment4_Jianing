| B | relu | sigmoid | tanh |
|---|---|---|---|
| 16 | 0.9553 (best 55, stop 65) | 0.9412 (best 113, stop 123) | 0.9513 (best 57, stop 62) |
| 32 | 0.9475 (best 60, stop 62) | 0.9016 (best 93, stop 97) | 0.9473 (best 88, stop 98) |
| 64 | 0.9430 (best 88, stop 97) | 0.8930 (best 76, stop 86) | 0.9447 (best 148, stop 158) |
| 128 | 0.9295 (best 107, stop 112) | 0.8920 (best 141, stop 150) | 0.8939 (best 54, stop 56) |
| 256 | 0.9103 (best 103, stop 103) | 0.8617 (best 129, stop 129) | 0.8845 (best 62, stop 65) |
| 512 | 0.9085 (best 183, stop 186) | 0.8500 (best 198, stop 200, not conv.) | 0.8841 (best 117, stop 118) |
| 1024 | 0.8726 (best 139, stop 142) | 0.7940 (best 198, stop 200, not conv.) | 0.8725 (best 161, stop 161) |

Val macro-F1 at the best epoch; settings {'patience': 10, 'min_epochs': 50, 'max_epochs': 200}; calls 21, unique trainings 21
