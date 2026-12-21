# Contributing

Bug reports, questions and pull requests are welcome. Please open an issue first for larger changes, so we can agree on the approach.

## Development setup

```bash
git clone https://github.com/damarobe/thicket-lab.git
cd thicket-lab
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: smaller CPU build
pip install -r requirements-dev.txt
uvicorn backend.main:app --reload       # backend reloads on code changes
pytest                                   # smoke tests, about 5 s
```

The frontend has no build step. Edit the files in `frontend/` and reload the browser.

## Where things live

| Change | Files |
|---|---|
| Forest generator, sensor models, voxel map | `backend/thicket/forest.py` |
| Completion network, posterior, priors | `backend/thicket/posterior.py` |
| Localization | `backend/thicket/localization.py` |
| Active perception, planner, supervisor, baselines | `backend/thicket/navigation.py` |
| Experiments and metrics | `backend/thicket/experiments.py` |
| Paper reference values | `backend/thicket/paper_reference.py` |
| REST endpoints | `backend/main.py` |
| 3D rendering | `frontend/js/gl.js` |
| Views | `frontend/js/*.js`, `frontend/index.html`, `frontend/css/style.css` |

## Conventions

- Keep the backend free of heavy dependencies beyond NumPy, SciPy and PyTorch.
- New methods or ablations go into the registries (`METHODS`, `ABLATIONS`, `STRESS` in `navigation.py`; `P_METHODS` in `experiments.py`); the frontend picks them up from `/api/status`.
- Keep seeds fixed in experiments so results stay reproducible.
- If a change alters replication numbers, re-run the affected sections, commit the new `results/replication.json`, and update `docs/REPLICATION.md` and the summary in `README.md`.
- If you retrain the default model, commit `models/completion_mdn.pt` with the training settings in the commit message.
- Documentation screenshots in `docs/images/` are taken at 1600 × 940.
