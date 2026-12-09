# Stage 25 thesis review record

The supervisor review copy integrates Stages 17–24 into the existing thesis. It retains the registered title, university front matter, original hypotheses, administrative fields, and research-assistance disclosure. Regime-switching remains the central subject. The original Google Docs manuscript was exported and preserved before editing. The exported DOCX has SHA-256 `0a274d671bf5ed3123cb19bac61692444f2548ef26bc962c3ce2b9500003570d`. The repository baseline was `5ea3800c90cc8e2eb8e1354948558fa8777e0028`. [Review manuscript](25_thesis_supervisor_review.docx) · [Original Google Docs manuscript](https://docs.google.com/document/d/12yEKnbpjUlitWsC29yG9x8SMVPtzkDb11fB7G9ItJ1U/edit)

## Manuscript changes

- The introduction and bilingual summaries now connect five research questions to the statistical models, robustness checks, forecast comparisons and practical applications. The literature review adds physical-market information, spillovers, learning models and event studies.
- Chapter 3 now explains native-price intervals, release availability, the exact multi-observation second moment, connectedness, learner objectives and event timing. It retains the original training and refitting conventions where they apply. The expanded analyses identify their separate split rules and label the repeatedly examined 2020–2026 period as later historical evaluation.
- Chapter 4 now integrates production, inventory, cross-market, learning, XLE, futures, petroleum-product and announcement evidence. Seven previously verified figures and a matched ranking table support the additions. The discussion, limitations and conclusions cover weak identification, historical vintages, loss concentration, model dependence and the observed Brent forecast failure.
- Appendix F points to data provenance, code, diagnostics and the numerical register. Appendices A–E retain their original evidence and research-assistance disclosure. The matrix preserves H1–H5, identifies H6–H10 as exploratory and records how the Stage 11A and Stage 21 labels map to the review copy. [Hypothesis evidence matrix](08_research_evidence_matrix.md)

## Mathematical and numerical checks

- Checked the signed percentage-log return and its positive-price condition, both transition orientations, Hamilton prediction and filtering, and the standardized Student-t scale. Checked the parallel Haas recursions, mixture mean and variance, and the second moment used as the forecast. The displayed equations are editable Word equations. [Notation and implementation links](../results/stage24/NOTATION.md)
- The existing independent multistep fixture compared the exact joint state and variance recursion with 400,000 paths. The verified chronology excludes target returns from their own forecasts. Stage 24 checked native target reconstruction, matched losses, available-event cutoffs and multiplicity. The review uses those calculations, including the Brent extrapolation failure and the distinct futures and spot observations. [Verification ledger](../results/stage24/verification.csv) · [Brent extrapolation](../results/stage24/brent_ridge_extrapolation.csv)
- The authoritative register covers 42 exact source-row selections. Table 13 comes from all 18 market, horizon and period winners in the matched scorecard, including its later numerical rankings. The existing original result tables and exhibit sources support the retained chapters. The five-observation XLE WTI-versus-Brent result, storage regression and WTI news result retain their paired or conditional uncertainty. [Numerical register](../results/stage24/evidence_register.csv) · [Matched rankings](../results/stage24/matched_rankings.csv)
- Fresh replay matched the original Stage 14 pilot and all Stage 16 bootstrap attempts. The original achieved designs still supply the full estimates for E14, E15 and E22 while those fresh replays continue. No new data, model families or experiments were introduced. [Final audit and computational status](../results/stage24/REPORT.md) · [Experiment ledger](../results/stage21/audit_ledger.csv)

## References and sources

Reviewed 63 bibliography entries, including the five references added for the expanded methods. The inherited entries were checked against DOI metadata, provider source pages and the Banca d’Italia working-paper record. In-text scholarly references were checked against the bibliography. The named data providers are retained with their source references. The GDELT citation now points to its data documentation. The repository separately documents the packages, data, release and vintage restrictions used in reproducibility. [GDELT data documentation](https://www.gdeltproject.org/data.html) · [Banca d’Italia working paper](https://www.bancaditalia.it/pubblicazioni/temi-discussione/2026/2026-1516/index.html?com.dotmarketing.htmlpage.language=1) · [Data availability](../DATA_AVAILABILITY.md) · [Software and reproduction](../REPRODUCIBILITY.md)

## Rendered layout

Microsoft Word rendered all 90 pages. The pre-appendix volume is 79 pages, and the English and Lithuanian summaries each fit on their own page. Visible numbering starts on page 7 at the contents. The compiled lists contain 24 figures and 17 tables, including the two Appendix D tables. The document has 16 numbered Word equations. The review checked heading and appendix order, page flow, symbol rendering and the bibliography. The caption and table split and the summary overflow found on the first pass were corrected. The extended appendix parameter table carries its header across pages. The original PNG and SVG are available for detailed figure inspection. [Manuscript](25_thesis_supervisor_review.docx) · [Figure sources](../results/stage24/FIGURE_SELECTION.md)

## Author and university decisions

- Complete the reviewer, project-task and signature fields through the university process. The review copy preserves their placeholders.
- Confirm final Lithuanian wording and the faculty’s required citation convention. The review copy retains the original author-date style. Confirm the assisted-research disclosure with the supervisor before submission.
- The revised manuscript is available for supervisor review. Full computational sign-off awaits the remaining E15 and E22 replay and reconciliation. The Google Docs original was preserved and the revised version is the repository Word copy. [Latest verified checkpoint](../results/stage24/verification.csv)

## Final matched-comparison revisions

The bilingual summaries identify the original 100-path study. The simulation discussion and conclusion now report the 400-path B comparison. Table 13 reflects the new XLE H20 validation ranking, and Appendix F describes the signed-off parts of the computational audit. The original source tables, university fields, equations and references are preserved.

Word rendered 90 pages before and after the edit. Page rasters were identical on 82 pages. The eight changed pages were checked in the rendered copy, including both summaries, the simulation discussion, Table 13, the conclusion and Appendix F. The contents and exhibit-list pages were unchanged. The final research graphs are linked from the repository figure selection. [Current results](../results/stage24/REPORT.md) · [Graphical evidence](../results/stage24/FIGURE_SELECTION.md)
