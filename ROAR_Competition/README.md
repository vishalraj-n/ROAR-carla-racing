# ROAR_Competition

Starter code for the ROAR competition. There's a [documentation](https://roar.gitbook.io/roar-competition-documentation/) accompanying this repository.

## Our submission (Fall 2026, Monza v1.1)

- **Solution:** `competition_code/submission.py`. It is a single self-contained file: controller code, racing line and learned policy weights are embedded, it runs on numpy only, and it reads no other file. `competition_runner.py` and `infrastructure.py` are unmodified.
- **Run:** `cd competition_code && python competition_runner.py`
- **Additional packages:** none, so there is no `requirements.txt`.
- **Special instructions:** none. The car sends `reverse=1` for one control tick at the standing start to engage the gear sooner; the organisers confirmed reverse is allowed. See `../instruction.txt` for details.
- **Other folders:** the `competition_code_*` folders are our alternative and development entries, not part of the submission.
