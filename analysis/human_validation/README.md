# Human validation scripts

Scripts that build a blind validation sample, score annotator labels against the judges, and check annotator drift:

- `build_sample.py` draws a stratified sample of cells and hides model identity.
- `build_blind_batches.py`, `build_form.py`, `build_excel_form.py`, `build_web_form.py` format the sample as batches and annotation forms.
- `score_model_annotator.py`, `score_three_way.py` and `annotator_drift.py` compare labels from annotators and judges.

They read the run outputs (`results_*`, `judgments_*`), which are not in this repository (see the top-level README). The annotators' labels and workbooks are not included.
