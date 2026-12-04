SoCSE Mini Project Report — LaTeX source
========================================

Title : Waveform-Level Synthetic Power-Trace Generation for Side-Channel
        Leakage Evaluation of AES on ARM Cortex-M0

HOW TO COMPILE
--------------
Option A (local, MiKTeX / TeX Live):
    latexmk -pdf main.tex
    (or run pdflatex main.tex three times to resolve the table of contents and references)

Option B (Overleaf):
    Upload this whole folder as a new project, set the main document to main.tex,
    compiler = pdfLaTeX, and click Recompile.

FILES
-----
    main.tex                 Document setup (A4, Times, 12pt, 1.5 spacing, SoCSE heading sizes).
    frontmatter/             Title page, certificate, declaration, acknowledgement,
                             abstract, list of abbreviations.
    chapters/                ch1_introduction ... ch7_conclusion, references, appendix.
    figures/                 All result figures (PNG), generated from the project's cached data.
    main.pdf                 Pre-compiled PDF (40 pages) for convenience.

WHAT YOU MUST FILL IN (placeholders in square brackets)
-------------------------------------------------------
    - [YOUR FULL NAME], [YOUR REGISTRATION NUMBER]
    - [Master of Science in Computer Science]  (your exact degree)
    - [Supervisor 1 Name], [Designation], [Supervisor 2 Name (if applicable)]
    - [Month, Year], [DD/MM/YYYY], academic year
    - University logo on the title page (replace the placeholder box in frontmatter/titlepage.tex)
    - Dashboard screenshots in Appendix B (figures/ + \includegraphics in chapters/appendix.tex)

FORMATTING
----------
    Matches the SoCSE guidelines: A4, Times New Roman, 12 pt body, 1.5 line spacing,
    justified, margins L=1.5in R=1in T=1in B=1in, chapter 16pt / section 14pt /
    subsection 12pt bold, figure captions below, table captions above, IEEE references,
    roman preliminary pages, arabic main pages.
