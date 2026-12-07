# History-Aware Adaptive Mathematical Game Recommendation Engine

Component 2 (C2) selects grade-appropriate mathematical games, difficulty tiers and unique questions for an AI-assisted robotic assessment. It supports research into early dyscalculia screening; it is **not** a clinical diagnostic system.

## Contribution and boundary

C2 combines deterministic educational constraints with learner history. It owns assessment progression, recommendations, question generation, response evidence and explanations. C1 validates physical responses; C4 consumes agreed evidence; the robot team owns movement, calibration, TTS and safety. XGBoost is optional assistance and never bypasses curriculum, prerequisite, repetition, uniqueness or completion rules.

## Architecture

- `api.py`, `schemas.py`, `service.py`: FastAPI boundary and team adapter.
- `core_service.py`: stateful workflow and evidence export.
- `recommendation/`: owner-approved R00-R11 planner, coverage and progression.
- `domain/`: curriculum and finite question pools.
- `prediction/`: frozen `TRANSFER_H2_GB_RT_OFF_v1`, Beta fallback and deterministic continuation.
- `infrastructure/`: SQLite persistence, events and migrations.
- `contracts/`: local adapters; shared C1/C4 contracts remain integration dependencies.
- `backend/config/adaptive_questions/`: policy/catalogue configuration.
- `backend/tests/adaptive_questions/`: C2 regression and interface tests.
- `backend/training/adaptive_questions/`: research evaluation utilities.

The verified runtime uses Python 3.12, FastAPI/Pydantic, SQLite, NumPy, scikit-learn and XGBoost. Install the versions pinned by `backend/requirements.txt`; the frozen model metadata remains authoritative for its artifact.

## Workflow

For a new learner: register -> demonstration event -> exactly three unscored trials -> one-time cube instruction -> mandatory Counting Tier A opening -> breadth pass -> confirmation -> personalized Tier A reassessment -> eligible area Tier B probes -> complete or honestly incomplete. Trials, invalid and unanswered events never become mathematical evidence. A returning learner resumes safely and does not repeat familiarization unless explicitly requested. Active tasks are returned unchanged after communication interruption.

Limits are 24 valid scored responses and 36 scored issuances. There is no overall assessment-time cap. Completion is checked before response-cap stopping; safety stopping is immediate.

## Games and areas

| Game | Tier A grades | Tier B grades | Example A | Example B |
|---|---|---|---|---|
| Counting | 1-5 | 1-5 | Place 3 cubes. | Place 8 cubes. |
| Comparison | 1-5 | 1-5 | Which is bigger, 2 or 5? | Which is bigger, 7 or 8? |
| Ordering | 1-5 | 2-5 | What comes between 2 and 4? | Count by twos. What comes between 2 and 6? |
| Place Value | 2-5 | 2-5 | How many tens in 24? | How many ones in 78? |
| Addition | 1-5 | 2-5 | Add 2 + 3. | Add 7 + 6. |
| Subtraction | 1-5 | 2-5 | Subtract 5 - 2. | Subtract 9 - 4. |
| Multiplication | 3-5 | 5 | Multiply 2 x 4. | Multiply 4 x 3. |
| Division | 3-5 | 4-5 | Divide 8 / 2. | Divide 9 / 3. |

Question pools are finite: Counting A 1-5/B 6-9; Comparison values 1-9 (A uses separated low values, B adjacent values); Ordering step 1 or 2 with results <=9; Place Value 11-99 with tens/ones prompts; Addition positive operands with answers <=18; Subtraction positive within 2-9; Multiplication tables 2-5 with products <=25; Division is exact using the approved 2-4 divisors and answers <=9. See `domain/v3_questions.py` for the executable catalogue.

Policy areas are Number Sense (Counting, Comparison, Ordering), Place Value, Additive Operations (Addition, Subtraction), and Multiplicative Operations (Multiplication, Division). They are not assumed to equal C4 reporting categories.

## Run locally

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m pytest backend\tests\adaptive_questions -q
```

The API router exposes `/adaptive-questions` and is mounted by the team backend. Database initialization uses `backend/app/modules/adaptive_questions/infrastructure/migrations/001_initial.sql`, followed by forward migration `002_v3_policy_state.sql`. Use only a disposable database for verification; never point tests at shared storage.

Assessment and simulation commands are listed in [TESTING.md](TESTING.md). The algorithm is specified in [ALGORITHM.md](ALGORITHM.md), and public integration contracts are in [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md).

## Current limitations

Shared C1 event semantics, the C4 contract, migration authorization, physical robot/TTS validation, educational/accessibility review, local model calibration and real-child validation remain external dependencies. The transfer model has held-out research evidence but has not been validated for local children.


## Current V3 Implementation and Code Flow

V3 is the current implementation of Component 2, based on the owner-approved R00–R11 recommendation policy. All new development and integration should follow the V3 execution path.

### V3 Core Files

| File | Responsibility |
|---|---|
| `api.py` | FastAPI endpoints and external requests |
| `schemas.py` | Request and response data models |
| `service.py` | Public C2 service interface |
| `core_service.py` | Main assessment workflow and service orchestration |
| `recommendation/v3_engine.py` | Current V3 recommendation engine implementing R00–R11 |
| `config/v3_policy.json` | V3 recommendation policy and thresholds |
| `domain/v3_questions.py` | Finite mathematical question catalogue, canonical identities, numerical progression and robot-task generation |
| `prediction/` | XGBoost prediction assistance and statistical fallback |
| `infrastructure/database.py` | Assessment persistence, learner history and session state |
| `migrations/002_v3_policy_state.sql` | Forward migration for V3 assessment state |
| `contracts/team_adapter.py` | C1/C4 integration adapters |

All paths above are relative to `backend/app/modules/adaptive_questions/`.

### V3 Execution Flow

```mermaid
flowchart TD
    A["api.py<br/>API Request"] --> B["service.py<br/>C2 Service Interface"]
    B --> C["core_service.py<br/>Assessment Orchestration"]

    C <--> D["infrastructure/database.py<br/>Learner History and Session State"]

    C --> E["recommendation/v3_engine.py<br/>R00-R11 Recommendation Engine"]

    F["config/v3_policy.json<br/>Policy Configuration"] --> E

    E <--> G["prediction/<br/>XGBoost / Beta / Rule-only"]

    E <--> H["domain/v3_questions.py<br/>Legal Questions and Numerical Progression"]

    E --> I["Selected Game, Tier and Question"]

    I --> J["core_service.py<br/>Persist Task and Prepare Response"]

    J --> K["Public Robot Task"]
    J --> L["contracts/team_adapter.py<br/>C1 / C4 Integration"]

    K --> M["Question and Voice Instruction"]
    K --> N["Numbered Cubes and Placement Zones"]

    M --> O["Robot Interaction"]
    N --> O

    O --> P["C1 Response Validation"]
    P --> C
```

### V3 Directory Reference

```text
backend/app/modules/adaptive_questions/
│
├── README.md
├── ALGORITHM.md
├── INTEGRATION_GUIDE.md
├── TESTING.md
│
├── api.py
├── schemas.py
├── service.py
├── core_service.py
│
├── config/
│   └── v3_policy.json
│
├── recommendation/
│   └── v3_engine.py
│
├── domain/
│   └── v3_questions.py
│
├── prediction/
│   └── Existing prediction and fallback modules
│
├── infrastructure/
│   └── database.py
│
├── migrations/
│   ├── 001_initial.sql
│   └── 002_v3_policy_state.sql
│
└── contracts/
    └── team_adapter.py
```

This is a reference to the primary execution files, not an exhaustive directory listing.

### Recommendation Decision Authority

The V3 recommendation engine is responsible for the final educational recommendation.

The decision process follows this hierarchy:

1. Mandatory educational and safety constraints.
2. Grade and prerequisite eligibility.
3. Outstanding assessment evidence obligations.
4. Mathematical question availability and progression.
5. Repetition constraints.
6. History-aware candidate ranking.
7. Optional prediction assistance within educationally equivalent candidates.
8. Final question selection and persistence.

XGBoost and Beta-Bernoulli predictions cannot override mandatory recommendation rules. Deterministic rule-only operation remains available when prediction mechanisms are unavailable.

### Current and Legacy Implementation

- **Current recommendation engine:** `recommendation/v3_engine.py`
- **Current mathematical question catalogue:** `domain/v3_questions.py`
- **Current policy configuration:** `config/v3_policy.json`
- **Main assessment orchestrator:** `core_service.py`
- **Public service interface:** `service.py`

Older modules may remain in the repository for compatibility, existing functionality and regression testing. Their presence does not make them the authoritative V3 recommendation entry point.

For new development, use the current V3 execution path. Do not directly integrate older recommendation implementations or remove existing modules without reviewing their dependencies.

### Related Documentation

- [ALGORITHM.md](ALGORITHM.md) — Detailed V3 recommendation logic.
- [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md) — API, C1, C4 and robot-task interfaces.
- [TESTING.md](TESTING.md) — Environment setup, automated tests and simulation execution.

### Verified Software Status

The V3 implementation has been transferred to the actual team repository and verified using the complete C2 regression suite.

- 114 automated tests passed.
- Zero test failures.
- Live synthetic assessment completed successfully.
- Actual XGBoost inference verified.
- Robot-task interfaces verified.
- Deterministic fallback operation verified.

Physical robot integration, shared-contract approval, shared database migration and educational validation remain separate integration activities.