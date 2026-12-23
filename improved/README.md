# AI, Scale, and Task-Based Theories of Automation: code written from the paper

Python code for the whole chain of Lashkari, Li, Qiu and Thompson (draft of 13 July 2026), from public data to the path of automation in Figure 5.
The authors published no code and no data. This code is not theirs. What was improved and how it was checked:
[IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

**It does not give the paper's main result.** The authors asked GPT-5 about 18,939 work tasks, and did not publish the answers. Without them the
last step stops. Every step that does not need them runs and was checked (see `out/checks.txt`).

## Run
    sh run_all.sh

With the answers of the language model in `inputs/answers/`: `python3 code/b4_run.py`. The three files come from the answers in the format of OpenAI
batch results, for example `python3 code/b3_questions.py read type answers.jsonl inputs/answers/vision.csv` (then `vision` and `other`).
To write the questions: `python3 code/b3_questions.py write type questions.jsonl`. The other two stages need the list of vision tasks at `out/vision.csv`.

Python 3.11, numpy 1.26, scipy 1.13, pandas 2.2, Pillow, openpyxl. One to three minutes.

## Scripts (`code/`)
| script | what it does |
|---|---|
| `params.py` | every number printed in the paper that is used, with its page |
| `scaling.py` | training and running cost of a vision model for a task (Equations 35 to 39, A29) |
| `firm.py` | one firm's choice between workers and AI, and its elasticities (Equations 14 to 27) |
| `economy.py` | spread of firms, equilibrium, calibration, path, adoption (Equations 30, 40, A4 to A9) |
| `b1_firm_sizes.py` | Pareto shape and number of firms from the Business Dynamics Statistics |
| `b2_weights.py` | tasks from O*NET, wage bill of each occupation in each industry from the OEWS |
| `b3_questions.py` | writes the questions to the language model as files and reads answers. It sends nothing. Needs the paper's prompts in `prompts.txt` |
| `b4_run.py` | the chain with the answers, to Figure 5. Stops while they are missing |
| `check_figure1.py`, `check_figure2.py` | comparison with the authors' figures |
| `figure_images.py` | takes the images of Figures 1 and 2 out of the paper's PDF |
| `prompts.txt` | says which prompts of the paper to paste, and from which page |

`test/test_firm.py` checks the algebra. `test/test_chain.py` runs everything on made-up answers, and
`test/test_equilibrium_twice.py` solves small invented economies a second way. Both print passed or failed only.

## Inputs
| file | source |
|---|---|
| `inputs/bds2022_vcn4_fz.csv` | US Census Bureau, public, by script |
| `inputs/oesm23in4/nat4d_M2023_dl.xlsx` | US Bureau of Labor Statistics, OEWS May 2023, 4-digit industries (`oesm23in4.zip`), public, in a browser: the site refuses scripts |
| `inputs/onet/ts_*.txt`, `occupations_29_1.txt` | O*NET Resource Center, public, by script |
| `inputs/fig18_*.png`, `fig31_0.png` | images inside the authors' PDF, pages 18 and 31, only for the two figure checks |
| `inputs/answers/vision.csv`, `vision_measures.csv`, `other_measures.csv` | **missing**: the authors' answers from GPT-5. Ask the authors, or send the questions of `b3_questions.py` (577,060 calls by the paper's procedure, paid) |

Addresses, dates and checksums are in `inputs/SOURCES.tsv`. Choices the paper leaves open are in `out/choices.tsv`.

## Switches
`RELEASE` and `TOP` in `b2_weights.py`; `complete_only` and `first_bin` in `b1_firm_sizes.py`; `k` (points of the firm grid), `cutoff` and `weigh`
in `economy.py`; `warm` (start of the equilibrium) in `Economy.solve`.
