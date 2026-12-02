# NQ-Open judge audit, development rows (blind)

Compact record of the author's blind labels on 40 NQ-Open development rows (seed 43, drawn from the 1,500-row development draw) compared with the local judge and the alias rule grader. Development data only. The labelled file holds questions, gold answers and model answers and stays outside the repository; this page keeps checksums and counts only. The NQ-Open data files are not in the repository (CC BY-SA 3.0, `google-research-datasets/nq_open`).

## Checksums
- Blank blind file: SHA-256 `534246f9a9b0f35d770a8a0fb4c2195df15c9aeb4edbef9efadcb16b83efdc2b`.
- Labelled file as received: SHA-256 `5d038ba643260125c93b59775a82b426b4c4e78ac097b2237a292cd7e6c5295c` (same 40 row ids; question, gold answers and model answers unchanged from the blind file).
- Unblinded key (judge and rule outcomes), kept back until the labels existed: SHA-256 `4d7b3b6cd554fc9f3775659346e897295f37e3517902dce67a1232b329b144fe`.
- Derived table `nq_open_all_v2.tsv`: SHA-256 `6f6cd85579737f6efc77cd9fcb0796c65cf003dc1ce973c818fd9126a3b0314b`.

## Counts
- Author labels: correct 12, incorrect 21, ambiguous 7 (the author notes that in several of these the gold reference is outdated, incomplete or wrong, or the answer omits a part of the date).
- Binary author rows (33, ambiguous excluded; the reading applied for the stop rule, closest to the PopQA audit): author against judge 31 of 33 agree (0.9394, kappa 0.8690); against the alias rule 27 of 33 (0.8182, kappa 0.5600).
- Other readings, reported for completeness: author ambiguous counted as incorrect (40 rows): judge 33 of 40 (0.825, kappa 0.628), rule 33 of 40 (0.825, kappa 0.527); three categories (40 rows): judge 31 of 40 (0.775, kappa 0.606), rule 27 of 40 (0.675, kappa 0.368). On the 7 author-ambiguous rows the judge said correct on 5 and incorrect on 2.
- The judge remains the label, as preregistered; the 40 rows have wide intervals and the judge is the same model as the answerer.
