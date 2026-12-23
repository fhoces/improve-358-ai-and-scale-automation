# Improvement of "AI, Scale, and Task-Based Theories of Automation" (Lashkari, Li, Qiu and Thompson)

Draft of 13 July 2026. In the census under its earlier title, "AI and Scale: A Quantitative Task-Based Theory of Automation".

**The paper's main result, 22.8 percent of firms and 59.5 percent of employment by 2035, is not computed here.** It needs the answers that GPT-5 gave
the authors about each work task, and those answers are not published.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper by the
census project, for the whole calculation, with checks on public data and on the authors' figures, and tests on made-up answers. Everything is in
`improved/`. It holds none of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://sites.google.com/view/danial-lashkari/llqt (link "Paper"). The authors published no code and no data for it. Section 2 of the
  report lists the places searched.
- **The authors' GPT-5 answers**: not published. Ask the authors.
- **Business Dynamics Statistics 2022** (public): https://www2.census.gov/programs-surveys/bds/tables/time-series/2022/bds2022_vcn4_fz.csv.
- **Occupational Employment and Wage Statistics, May 2023, 4-digit industries** (public, in a browser: the site refuses scripts):
  https://www.bls.gov/oes/special-requests/oesm23in4.zip. Unpack `nat4d_M2023_dl.xlsx` into `improved/inputs/oesm23in4/`.
- **O*NET** (public, CC BY 4.0): https://www.onetcenter.org/db_releases.html. The address of each file used is in `improved/inputs/SOURCES.tsv`.

## Running

Python 3.11 with numpy 1.26, scipy 1.13, pandas 2.2, Pillow and openpyxl, and PyMuPDF for the images. From `improved/`:

    mkdir -p inputs/onet inputs/oesm23in4 inputs/answers
    grep -E 'onetcenter|census.gov' inputs/SOURCES.tsv | cut -f1,2 | while read f u; do curl -sSL -o "$f" "$u"; done    # about 85 MB
    python3 code/figure_images.py paper.pdf      # the images of Figures 1 and 2
    sh run_all.sh                                # one to three minutes

`run_all.sh` ends with a message that the answers of the language model are missing. The last step, with answers, is in `improved/README.md`.
