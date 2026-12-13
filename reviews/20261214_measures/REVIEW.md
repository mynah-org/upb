# Independent implementation review

The reviewer read the actual M1--M4 source, pure tests, and frozen measure
specification. The review was read-only; no worker state or repository file was
changed by the reviewer. The initial review found fail-open joins and missing
outputs in M1--M4. Those findings were reconciled below after implementation
changes and reruns.

The initial pure test result was 5 passed. After the fixes and added regression
cases it is 6 passed.

## Findings received

1. M1 did not consume the recognizer result or report twin false alarms.
2. M1 accepted incomplete token joins and could collapse duplicate panel rows.
3. M2 was fail-open on missing joins/timing, counted a final substitution as
   finished text, and did not encode its frozen branch.
4. M3 silently accepted unequal/incomplete inputs and lacked per-phone-type
   error rows.
5. M4 counted all target tokens as clean and did not fail closed on scan joins,
   path differences, duplicate keys, or scan errors.
6. Worker utilities lacked an output containment guard.

## Review conclusion

The implementation was changed for each finding. Final authority remains
conditional on the rerun tables and the statuses in M1--M4: an incomplete
recognizer or truncated arm is reported UNSUPPORTED rather than converted into
a decision. Passing pure tests is not by itself verification.

## Follow-up review

The follow-up review read the patched files and found additional strictness
requirements. Those were also applied: M1 now gates on valid Kabyle and parent
recognizer cells and complete probe pairs; M2 refuses duplicate or empty joins
and uses exact post-text timing; M3 checks reference equality and item status;
M4 records an explicit SNR/edge clean predicate and requires the corpus/panel
inputs. The final JSON statuses preserve the resulting UNSUPPORTED outcomes.

The final independent follow-up found no remaining concrete blockers. It noted
that the pure tests do not directly execute every CLI-level gate; those gates
were exercised by the worker reruns and their outputs retain the required
UNSUPPORTED statuses.
