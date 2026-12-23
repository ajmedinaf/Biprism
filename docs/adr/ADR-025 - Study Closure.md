# ADR-025: Study closure

Date: 2026-12-23. Status: applied. The owner asked for the study to be corrected and closed and delegated the choices. The owner has not yet reviewed this record.

## Context

An audit before publication found that Biprism was not ready to close. The previous texts claimed a proven freeze for every study, which Git does not support for PRE-MIS-004. They gave a main place to a Line 2 result that a two-letter comparison explains. Several pages contradicted later results.

## Decision

1. The study is closed. [`docs/research.md`](../research.md) is the final record and [`docs/claims.json`](../claims.json) its machine-readable form.
2. Lines 1 and 3 and the retrieval study are the main results. Line 2 is secondary, with its design flaw stated next to it.
3. Verdicts stay as their rules gave them. A verdict is not rewritten because its design was poor; its reading changes, and [errata](../errata.md) says why.
4. Each study carries a grade for the evidence of its freeze, from times that GitHub recorded.
5. Frozen protocols and result files are not edited. Older reports stay, with a notice at the top.
6. A new experiment is a new study with a new identifier. It starts from the [protocol template](../protocol-template.md) and does not reopen a verdict here.

## Consequences

Closed means that the record is complete, consistent and checkable. It does not mean that the findings were confirmed by others. There has been no outside review, reproduction or full human audit of labels. The author made the human labels of the study and supervised it.
