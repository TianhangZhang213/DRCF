# Static validation report

Validation performed for this packaged source snapshot:

- All six Python scripts parse successfully with Python's AST parser.
- The manuscript task settings were checked against the script constants:
  - PU: N15_F04 → N09_F10; 64 kHz; window/stride 2048/1024; delays 15/20/32.
  - CWRU: 3HP → 0HP; 12 kHz; window/stride 1024/512; delays 2/3/4.
  - HUST: 30Hz-L2 → 20Hz-L3; 25.6 kHz; window/stride 1024/512; delays 3/11/20.
- All three training scripts use seeds 1, 7, 24, 124, and 999.
- The training scripts define Theiler W = 8 and minimum diagonal-line length = 3.
- The code does not bundle original datasets, generated feature caches, checkpoints, or result files.
- Dataset paths are configurable using environment variables documented in the root README.

Not performed in this packaging environment:

- full preprocessing on the original PU, CWRU, and HUST data;
- full GPU training for all five seeds;
- frozen target-test evaluation;
- independent clean-machine reproduction of the manuscript's reported numerical results.

Therefore, this report certifies static syntax/configuration checks only. It does not claim a complete end-to-end reproduction run.
