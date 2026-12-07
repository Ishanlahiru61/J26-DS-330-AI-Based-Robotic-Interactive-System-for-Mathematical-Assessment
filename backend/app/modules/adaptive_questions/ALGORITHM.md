# C2 V3 Recommendation Algorithm

Policy: `C2_RECOMMENDATION_POLICY_PP2_V3_OWNER_APPROVED`.

| Rule | Purpose and decision/state effect | Simple example | Implementation / tests |
|---|---|---|---|
| R00 | Isolate three familiarization trials from scored evidence and reserve identities. | A trial answer is never exported to C4. | `v3_engine.py::trial`; trial tests |
| R01 | Open a new scored assessment with Counting Tier A. | First scored game is Counting. | `V3Planner._candidate_specs`; policy tests |
| R02 | Retain only grade/tier eligible games. | Grade 1 cannot receive multiplication. | `curriculum.py`, `v3_engine.py`; curriculum tests |
| R03 | Enforce mathematical prerequisites. | Locked operations are filtered. | `V3Planner._candidate_specs`; prerequisite tests |
| R04 | Maintain breadth, confirmation, reassessment and probe obligations. | An unseen game remains outstanding. | `_sync_obligations`; coverage tests |
| R05 | Classify latest two current-session valid Tier A outcomes. | `[1,0]` is INCONSISTENT. | `classify`; classification tests |
| R06 | Avoid more than two consecutive same-game scored tasks when an alternative exists. | A third Counting task yields to another eligible game. | `_candidate_specs`; repetition tests |
| R07 | Rank obligations using current errors, historical risk, coverage and probes. | A new error receives early confirmation. | `_candidate_specs`; ranking tests |
| R08 | Optionally rank educationally equivalent candidates using prediction support. | XGBoost can order equivalent games, not unlock one. | `choose`, `predictor.py`; prediction tests |
| R09 | Progress unused content after correctness and preserve downgrade recovery after Tier B error. | Correct answer selects a harder unused identity. | `_select_spec`, `downgrade_active`; progression tests |
| R10 | Complete only when obligations are satisfied; otherwise stop safely/honestly at limits or exhaustion. | Exhausted required pool gives INCOMPLETE. | `status`; completion tests |
| R11 | Enforce canonical identity uniqueness and finite progression. | `2x4` and `4x2` share identity. | `v3_questions.py`, `_select_spec`; uniqueness tests |

## Execution order

```text
load learner/session -> return active persisted task if present
apply safety/terminal checks -> complete required familiarization
initialize/synchronize evidence obligations
check successful completion before operational caps
build grade/prerequisite/finite-pool candidates
apply uniqueness, progression, downgrade and repetition constraints
rank by R07; group educationally equivalent candidates
optionally apply XGBoost, else Beta, else deterministic ordering
persist recommendation, decision trace and public robot task atomically
record validated outcome or operational non-scoring event
update obligations/classification and repeat
```

Performance uses the latest two **current-session valid Tier A** observations: fewer than two = INSUFFICIENT; two correct = STRONG; two incorrect = WEAK; mixed = INCONSISTENT. Previous-session evidence is separate and affects historical-risk priority, not current classification.

Canonical identities span tiers, normalize commutative operands, reserve trial content and are consumed even after invalid/unanswered issuance. Correct responses seek harder unused content; incorrect responses seek a different equivalent/lower item. Finite-pool or progression exhaustion produces an explicit incomplete result rather than fabricated evidence.

Prediction target is 0.65. The frozen `TRANSFER_H2_GB_RT_OFF_v1` uses strict-prior features and may abstain by applicability/equivalence group. The Beta-Bernoulli estimate requires two same-game prior observations; deterministic rule order remains independently operational when both mechanisms are unavailable. Every decision records source, applicability and explanation.
