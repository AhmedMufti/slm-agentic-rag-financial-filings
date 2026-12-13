# Judge validation scripts

Scripts that check the LLM judges against a deterministic reference, in order:

1. `step1_numeric_match.py` matches numeric answers to the gold value.
2. `step2_provenance.py` checks which run each judged cell came from.
3. `step3_corrected.py` re-scores cells after the numeric matcher fixes.
4. `step4_adjudicate.py` adjudicates the disagreements.
5. `step5_audit_agreements.py` audits judge-to-judge agreement.

They read the run outputs (`results_*`, `judgments_*`), which are not in this repository (see the top-level README). Each script writes into its own `out/` folder.
