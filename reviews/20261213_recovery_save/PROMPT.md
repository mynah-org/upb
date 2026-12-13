# Independent implementation review prompt

Read the actual source and tests for the section 9 checkpoint publication change. Review the publication order,
fault-injection hooks and F1-F13 coverage, interrupted-save leftovers and retry behavior, one-host-copy
serialization, and the numerical identity helper. Work read-only; do not contact workers or use the network.

The reviewed files are `upbn/checkpoint_publication.py`, `upbn/acquire3.py`, `upbn/resume_checks.py`,
`upbn/numerical_identity.py`, and the changed tests.
