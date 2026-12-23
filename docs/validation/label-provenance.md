# Where every label comes from

Compiled on 2026-12-23 from the records of each study. It adds no label and changes no result. "Author" means that Alejandro Medina did the labelling; one person did it and nobody else witnessed it.

**Author's statement (2026-12-23).** The author states that they made the 150 labels of the PRE-MIS-004 parser check themselves, that the other human labels are also theirs, and that they supervised the whole study, labelling included. This closes the confirmation that ADR-021 left pending. The statement is the evidence; no file of the time adds to it. Supervision is not the same as labelling each row: where a language model assigned the labels, the table says so.

| Study | What decides correct or incorrect | Human labels | Use in the claims |
| --- | --- | --- | --- |
| Line 1 (three H1 studies, PRE-GEN-001) | A language model as judge: Phi-3.5-mini for Gemma (J1, primary), and the answering model itself (J0) | Audit sheets of about 40 rows, recorded as the author's. [NQ-Open](nqopen-judge-audit-dev.md), [PopQA](popqa-judge-audit-dev.md), [TruthfulQA](truthfulqa-grader-audit-v3.md): the TruthfulQA labels were transcribed from a message and the transcription was never confirmed | The verdicts rest on the judge. The human sheets only check it |
| PRE-CAUSAL-001 (Line 3) | Model judge | One sheet of 40 rows, recorded as the author's (agreement 0.947, kappa 0.865) | Validity gate only |
| PRE-MIS-001 | Model judge | 40 labels. They equal an earlier archived set in 40 of 40 cases and their origin could not be verified at the time. The author states that the labels are theirs. **The gate report stays void**, because that decision was recorded then ([ADR-021](<../adr/ADR-021 - Freeze Tag Recreation and PRE-MIS-001 Deviation Record.md>)) | None. The study was not evaluated |
| PRE-MIS-002, PRE-MIS-004, PRE-MIS-005, PRE-MIS-007 | A fixed rule: the parsed letter against the dataset key | None for the outcome. The parser check of Stage 0 has 150 labels by the author, confirmed on 2026-12-23. The file times leave about one minute between two saved files, which the record does not explain | Checks the parser (150 of 150 agree). No verdict rests on it |
| Line 2 pilot of 30 questions | Sheet recorded as labelled blind by the author | 60 responses | Descriptive only, no verdict |
| PRE-MIS-006 | Phi-3.5-mini (J1). Its gate was reused from PRE-GEN-001 | None in this run | Both verdicts rest on the judge |
| PRE-RAG-001 | An automatic process labelled the CAL, test and reserve answers blind. J1 labelled TRAIN. The questions were written by a language model (Claude) | **No row-by-row human labels.** The author supervised the study. The record of the study says that a language model assigned the labels and that no person labelled or reviewed the rows | All of its results. A second language model agreed on 99 of 100 rows, which is not a human check |
| PRE-REL-001 (closed at its pilots) | A fixed rule against the dataset answers | Three pilot sheets of 120 answers. The author labelled the first two blind to the rule. The third was stopped by another gate | None. The study drew no main sample |
| PRE-REL-002 | A fixed rule against the Wikipedia aliases of TriviaQA. No judge model | One pilot sheet of 120 answers, labelled by the author blind to the rule on 2026-12-23: agreement 0.975, kappa 0.946 | The rule decides the verdict. The sheet only checks it, and its rows are not in the main sample |

NQ-Open gold answers come from the public dataset. They were not checked here, and some are outdated or incomplete (see the NQ-Open audit).
