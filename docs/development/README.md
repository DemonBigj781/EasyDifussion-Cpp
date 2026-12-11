# Engineering migration documentation
Read these documents before modifying the migration:
- MIDDLEWARE_HANDOFF.md — architecture, constraints, the three distinct engine states, and the resume snapshot.
- IMPLEMENTATION_HISTORY.md — chronological engineering decisions and implementation inventory.
- PIPELINE_CONTRACT.md — required inference and maintenance behavior.
- BUILD_VALIDATION.md — observed build outcomes, errors and reproducible checks.
- WORKTREE_INVENTORY.md — current source changes and generated inventory.
The original upstream snapshot is a diagnostic baseline only. The existing consolidated engine is a behavior reference. The new unified middleware is the production target.

These describe local experimental work, not a released implementation. Later dated build evidence supersedes older handoff status. Never treat a simulated resource test as neural inference validation.
