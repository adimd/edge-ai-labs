# Lab NN: Title

**Block X, name** · Laptop / ESP32-S3 board · About N hours · Feeds ...

## Aim

One or two sentences: what students do and why.

**Hand in:** the tables, figures and answers you will mark.

## Theory

One page at most: the idea, one table or formula, and one **worked example** with numbers.

## Procedure

1. Numbered steps, each with the exact command:

   ```
   python labs/labNN_name/labNN.py
   ```

2. Steps that change one thing and ask what happened.

## Results

| Table students fill in | Value |
| --- | --- |
| | |

**What you should see:** the expected range, so students know when something is wrong.

## Viva questions

1. Three or four questions answered from the student's own numbers.

## Exit ticket

One question answered in a few lines, linked to the project.

---

## Code conventions

- One script `labNN.py`, sections separated by `# %%` so they run cell by cell in VS Code.
- Start with the `ROOT` / `sys.path` lines so the script runs without installing the repo.
- Use `utils.epochs(normal, fast)` for epochs and smaller data in fast mode, so the smoke test stays quick.
- Save outputs under `utils.results_dir(__file__)`; never write elsewhere in the repo.
- Board code that can be plain C goes in a `.h` file with no Arduino calls, and gets a native check.
