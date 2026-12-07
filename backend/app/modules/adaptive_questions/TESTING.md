# C2 Testing and Reproduction

Run from the repository root in a Windows VS Code PowerShell terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -c "from backend.app.modules.adaptive_questions.core_service import Component2Service; print('C2 import OK')"
python -m pytest backend\tests\adaptive_questions -q
```

The last verified isolated run produced 114 passed, 0 failed/skipped/xfailed. Documentation-only updates did not trigger a new full run; do not claim the transferred repository passes until it is tested there.

Targeted checks:

```powershell
python -m pytest backend\tests\adaptive_questions\test_robot_task_interface.py -q
python -m pytest backend\tests\adaptive_questions\test_v3_stabilization.py -q
python -m pytest backend\tests\adaptive_questions\test_trained_ml_workflow.py -q
```

Use temporary SQLite paths for migration and assessment checks. Never use a shared/production database. Test both a fresh database and a disposable copy of the previous C2 schema; preserve `001_initial.sql` and apply `002_v3_policy_state.sql` forward.

Research utilities (see each module's `--help` before execution):

```powershell
python -m backend.training.adaptive_questions.v3_simulation --help
python -m backend.training.adaptive_questions.v3_audit --help
```

The hybrid approach is the normal V3 path; rule-only and prediction-failure modes are existing controlled configurations in the simulation runner. Full 3,300-session evaluation is not required for a source transfer check. The ten-student reference package is extracted from already verified runtime traces rather than rerunning simulations.

Verified environment details are retained in the final evidence package (`ISOLATED_ENVIRONMENT_VERSIONS.json`). Python 3.12.16 and XGBoost 3.4.1 were used for final verification; install the repository-pinned FastAPI/Pydantic/scikit-learn/NumPy versions rather than guessing or editing shared specifications.
