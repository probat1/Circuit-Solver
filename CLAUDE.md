# Circuit solver

Solver in `circuit_solver/`, Streamlit page in `app.py`.

`pytest` runs the tests. `circuit_solver/` must not import `numpy`.

## Writing

- README and docs: no emojis in headings, no "Key Features" marketing, no "it's not just X, it's Y".
- Use the standard technical term in code, comments, docs and commits: mock, timeout, emulator, fixture.
- Comments say why, never what the code does.
- Commits: short, lowercase, imperative. `fix token refresh bug`, not `feat(auth): enhance JWT lifecycle resilience`.
- When rewriting the README, ask for a few paragraphs the owner wrote and match that voice.

## Accuracy

- Say what was tested and how. Don't claim a check that didn't happen.
