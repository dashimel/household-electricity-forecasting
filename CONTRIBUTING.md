# Working on the electricity project

To work with the actual branch history from the submission, clone the bundled repository:

    git clone repository.bundle electricity-review
    cd electricity-review
    git log --all --graph --oneline --decorate

The bundle contains local feature branches and merge commits. This is an individual project. A commit identifies a change; it does not establish peer review. The bundle is a read-only clone source. To share future work, use a separately authorized Git remote.

## Example change workflow

For example, to investigate a monthly forecast-error view, branch from main:

    git switch main
    git switch -c feature/monthly-errors

Make one focused change. If the data pipeline changes, rerun the audit. If model inputs change, confirm they are available by the forecast deadline and compare the same scored dates. Explain the impact on existing results. Stage the relevant files, inspect the staged diff, and commit with a message describing what changed.

## Run the same checks as the continuous integration workflow

From the repository root with Python 3.12:

    python -m pip install -r requirements-dev.txt
    ruff check src tests
    ruff format --check src tests
    python -m unittest discover -s tests -v
    python tests/check_reproduction.py
    python -m src.dashboard

The reproduction check rebuilds model outputs from the included daily data in an isolated directory. It checks the chosen models, prediction dates and values, validation metrics, and subgroup results. For an intentional model change, review and document the differences before refreshing reference outputs.

## Review and merge

Use the pull-request template when reviewing a branch on a shared GitHub repository. For an offline individual review, inspect the same evidence with:

    git diff main...HEAD
    git log main..HEAD --oneline

When ready, merge the reviewed branch into main with a merge commit. The GitHub Actions workflow is configured for pushes, pull requests and manual runs on GitHub. The local checks above also work offline once dependencies are installed.
