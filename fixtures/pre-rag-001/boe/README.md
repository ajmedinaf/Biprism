# Corpus A questions (BOE)

`questions.jsonl` holds questions about 16 consolidated texts, with short excerpts of them.

Fuente de los datos: Agencia Estatal Boletín Oficial del Estado (https://www.boe.es), consulted on 2026-12-22. The consolidated texts are informative and have no legal value; the official text is the one published in the BOE. The excerpts were cut and selected; the BOE does not endorse this work. The questions were written automatically and no person has reviewed them.

`test-sheet.csv` holds the test and reserve questions with the answers that Gemma 3 4B IT gave, and a label column. The author filled the first 50 rows by hand on 2026-12-24 ([audit](../../../docs/validation/pre-rag-001-human-audit.md)). The rest is empty, so that others can check the labels of the study.
