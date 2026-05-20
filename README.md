# Thesis Template — Enhanced Adaptive PINNs for Allen-Cahn Equation

## Structure

```
thesis/
├── main.tex                    # Master document — compile this
├── settings.tex                # Packages, commands, page layout
├── references.bib              # All 25 BibTeX references
│
├── preliminary/                # Front matter
│   ├── title_page.tex
│   ├── declaration.tex
│   ├── certificate.tex
│   ├── dedication.tex
│   ├── acknowledgement.tex
│   ├── abstract.tex
│   └── abbreviations.tex
│
├── chapters/                   # Main body
│   ├── 01_introduction.tex
│   ├── 02_literature_review.tex
│   ├── 03_methodology.tex
│   ├── 04_results.tex
│   ├── 05_discussion.tex
│   └── 06_conclusion.tex
│
├── appendices/
│   ├── appendix_a_code.tex     # Key code listings
│   └── appendix_b_data.tex     # Full results tables
│
└── figures/                    # Copy report_figures/ here
```

## How to Compile

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Copy Figures

```powershell
Copy-Item -Path "D:\pinns-canpinns-research\report_figures\*" -Destination "D:\thesis\figures\" -Recurse
```

## TODO Items (marked in .tex files)

- [ ] Fill in university name, supervisor name, your name throughout
- [ ] Add your actual experimental data to `appendix_b_data.tex`
- [ ] Complete the ablation study results in `04_results.tex`
- [ ] Write the literature review summary paragraph
- [ ] Add university logo to `figures/university_logo.png`
- [ ] Set correct Python and PyTorch versions in `appendix_b_data.tex`

## Git

This folder is its own separate repository (not inside pinns-canpinns-research).

```bash
cd D:\thesis
git init
git add .
git commit -m "Initial thesis template"
git remote add origin <your-thesis-github-repo-url>
git push -u origin main
```
