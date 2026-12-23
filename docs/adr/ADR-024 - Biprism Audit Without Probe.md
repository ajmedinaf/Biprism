# ADR-024 - Biprism Audit Without Probe

- Status: applied (2026-12-23) under the cut rule that the owner approved before PRE-RAG-001 was run; for review by the owner.
- Context: PRE-RAG-001 tested whether a layer-17 probe adds enough to black-box signals to justify a product that needs model weights. The rule was fixed beforehand: only a GO puts the probe in the product. The final verdict is INCONCLUSIVE ([record](../validation/pre-rag-001-result.md)).
- Decision: Biprism Audit uses black-box signals only. The probe stays in the research code (`biprism.rag`) and is not offered as a feature.
- Reasons: the gain in the second corpus was +2.5 points where 6.6 were needed; with the threshold fixed on CAL the version with the probe reached 84.2% accuracy in laws, below the 90% target, and the black-box one 90.4%; a probe also needs the weights, which most deployments behind an API do not give.
- Alternatives considered: shipping the probe as experimental (rejected, because the rule does not allow it); declaring the probe useless (rejected, because the data do not exclude a useful gain and it did help in laws).
- Revisit when: a new preregistered study with fresh questions, human labels and a second model gives a GO.
