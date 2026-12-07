# C2 Integration Guide

The implemented FastAPI router has prefix `/adaptive-questions`:

| Method | Path | Purpose |
|---|---|---|
| POST | `/learners` | Register/update a pseudonymous learner (`pseudonymous_child_id`, `grade`). |
| POST | `/learners/{id}/sessions` | Start or resume a session. |
| GET | `/sessions/{session_id}/next` | Return the persisted active task or next recommendation. |
| POST | `/validated-responses` | Record a C1-validated response. |
| GET | `/learners/{id}/evidence` | Export C2 mathematical evidence. |

Example:

```json
{"pseudonymous_child_id":"ST001","grade":1}
```

```json
{"session_id":"...","question_instance_id":"...","validated_cube_count":5,"event_id":"unique-c1-event","response_ms":4200}
```

Demonstration completion and one-time cube acknowledgement exist as local service methods, but are not yet public routes. Assessment status, safety/supervisor stop and wider retry semantics are likewise pending shared orchestration agreements; do not invent network contracts for them.

## C1 boundary

C1 supplies stable learner/session/task/event identifiers, validated cube count, first-attempt correctness context, invalid/unanswered events, retry identity, timing and safety signals. Event IDs must be idempotent. Retries return the same active task; trials and scored phases remain separate. C2 records invalid/unanswered as operational events but excludes them from valid mathematical evidence.

## C4 boundary

`GET .../evidence` exports current valid evidence with game, tier, outcome, session/provenance and completion context. Historical evidence is distinguishable from current-session evidence. Trials, invalid and unanswered attempts are excluded. Missing obligations and recommendation explanations are C2-local until the shared C4 schema is agreed.

## Public robot task

| Game | `voice_instruction_text` | `numbered_cubes` | `placement_zones` |
|---|---|---|---|
| Counting | Place 6 cubes. | `[6]` | `["left"]` |
| Comparison | Which is bigger, 2 or 5? | `[2,5]` | `["left","right"]` |
| Ordering | What comes between 2 and 4? | `[2,4]` | `["left","right"]` |
| Place Value | How many tens in 24? | `[2,4]` | `["left","right"]` |
| Addition | Add 2 + 3. | `[2,3]` | `["left","right"]` |
| Subtraction | Subtract 5 - 2. | `[5,2]` | `["left","right"]` |
| Multiplication | Multiply 2 x 4. | `[2,4]` | `["left","right"]` |
| Division | Divide 8 / 2. | `[8,2]` | `["left","right"]` |

Counting has one input; every other game has two ordered inputs. Place Value supplies tens then ones. Repeated values must be preserved. The payload also contains a stable task/question identifier and `robot_action`; expected-answer metadata is private and must never enter the public payload.

C2 defines this interface only. Robot arms, cube retrieval/availability, calibration, synchronization, collision avoidance, TTS pronunciation and hardware safety belong to the physical integration team.
