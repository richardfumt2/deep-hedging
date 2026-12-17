# ICML formatting provenance

The assignment requires double-column ICML format and a maximum of five main-text pages, excluding references and the contribution statement. The supplied sample uses ICML 2025. The audited report uses that layout, named author mode, and a course-report notice instead of claiming conference acceptance/publication.

## Source and recovery

Official specification: https://icml.cc/Conferences/2025/AuthorInstructions  
Official example: https://media.icml.cc/Conferences/ICML2025/Styles/example_paper.pdf  
Official distribution: https://media.icml.cc/Conferences/ICML2025/Styles/icml2025.zip  
Publicly readable style source used for recovery: https://github.com/clearlab-sustech/WorldModelSurvey/blob/main/icml2025.sty

The audit environment could read the published style source through web retrieval but could not download the official ZIP into its container. Therefore the local `icml2025.sty` is a **recovery of the published formatting declarations, not a byte-identical copy of the official archive**. Comments/whitespace and some diagnostic wording were normalized. This distinction is disclosed rather than represented as a verified pristine upstream file. Original style/maintainer attribution is retained in the source header. This package makes no claim to a style-file license beyond that supplied by its upstream authors.

The recovery retains the ICML page geometry, type sizes, fonts, section/abstract/title/author formatting, algorithms, captions, citations, paragraph/list spacing, and built-in margin checks. The report itself changes no margins, column widths, text height, or body font size. The running header is set explicitly outside the title group for compatibility with the installed fancyhdr. The first-page notice is replaced with an accurate ELEN E6885 course-report statement; `[accepted]` is used only to show the named author, not to claim an accepted ICML paper.

## Verified compiled layout

- US Letter: 8.5 by 11 inches (PDF 612 by 792 points).
- Two columns, text width 6.75 inches, column gap 0.25 inches.
- Text height 9 inches, body 10-point Times-compatible type.
- ICML title/abstract/section/algorithm/table/figure conventions.
- All PDF fonts embedded; no Type 3 fonts.
- Five main-text pages; references and contribution statement on page six.
- No undefined citation/reference warnings or overfull boxes.
- Name and UNI on the first page and in document metadata.

`python scripts/validate_report.py` repeats the machine-readable checks after building. Visual inspection of all six rendered pages is separately documented in the audit. The layout matches the published specifications; the checks are not an official conference or instructor acceptance certification.

A network-enabled user may replace the recovered style with the unmodified `icml2025.sty` from the official ZIP, rebuild using `python scripts/build_report.py`, and rerun validation. Such an upstream-file replacement was not tested here. Preserve this provenance record when reporting what was actually audited.
