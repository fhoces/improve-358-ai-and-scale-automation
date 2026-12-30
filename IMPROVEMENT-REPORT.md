# Improvement report: AI, Scale, and Task-Based Theories of Automation

**The paper's main result (22.8 percent of firms and 59.5 percent of employment by 2035) is not computed here.** It needs the answers that GPT-5 gave the authors about each work task, and those answers are not published. This is code for the whole calculation, checked wherever public data or the authors' figures allow it.

| | |
|---|---|
| Study | AI, Scale, and Task-Based Theories of Automation (in the census under its earlier title, AI and Scale: A Quantitative Task-Based Theory of Automation) |
| Authors | Danial Lashkari, Wensu Li, Christina Qiu and Neil Thompson, 2026 |
| Version used | draft of 13 July 2026, https://sites.google.com/view/danial-lashkari/llqt |
| Census score before | 2 of 6: method described, code and data not published |
| Census score after | 3 of 6: code now exists, and it does not reach the main result; mark "our code" |
| Date | 23 December 2026 |
| Done by | Claude Opus 5.6, under the census project's improvement protocol |
| Cost | 6.80 dollars at API list prices: 3.70 for the searches, the code and its checks and 3.10 for the second check and this repository |

## 1. Summary
The paper prints every equation and every parameter, but the authors published no code and not the answers that GPT-5 gave them about each work task. This adds Python code for the whole chain, and checks on public data and on the authors' figures for each part that does not need those answers. The score of 3 means that code exists and that the main result, automation in 23 percent of firms with 60 percent of employment by 2035, still cannot be computed.

## 2. What the authors published
The paper and slides. Searched on 23 December 2026: DataCite (Harvard Dataverse, openICPSR, Zenodo, Dryad), no candidate; GitHub, repositories, accounts by the authors' names and the MIT FutureTech organisation, nothing for this paper; Zenodo, nothing relevant; Hugging Face, nothing; the author's page of the paper, links to the paper and slides only. openICPSR's own search and Harvard Dataverse's did not answer the script. OSF refuses scripts and was not asked again; a search of 18 November 2026 found nothing there.

## 3. What was improved
All of it is in `improved/`.
- **Cost of AI for a task** (`code/scaling.py`): from a tolerated error rate and a number of classes to the compute needed to train and run a vision model.
- **The firm's choice** (`code/firm.py`): which work goes to AI given prices and the firm's size, with the paper's elasticities.
- **Firm sizes and industries** (`code/b1_firm_sizes.py`, `code/b2_weights.py`): computed from public files of the Census Bureau, the Bureau of Labor Statistics and O*NET.
- **Questions to the language model** (`code/b3_questions.py`): writes the questions as files once the paper's prompts are pasted in, and reads the answers. Nothing was sent.
- **The economy** (`code/economy.py`, `code/b4_run.py`): equilibrium, calibration to the adoption rates of 2023, and the path to 2075.

## 4. How it was checked
By the agent that wrote the code:
- Spread of firm sizes from public data: 3.689, printed 3.7.
- Industries: 247, printed 247.
- Training cost against Figure 2: for 14 tasks with two classes, a median gap of 0.35 percent in the logarithm of the cost.
- Figure 1: all six panels drawn again, with a largest gap of 0.6 percent of the panel's scale.
- Elasticities against numerical derivatives: passed.
- The whole chain on made-up answers: passed. No number from it is reported.

By a second agent, which had not written the code:
- Everything run again: the same outputs.
- Every equation of the chain read again on the pages of the paper: the code follows them.
- The equilibrium has no printed result to compare with, so it was solved a second way on six small invented economies. There, each firm searches directly for its highest profit and a root finder looks for prices and output. Wage, output, industry prices, automation in every firm and both adoption rates agree. Three errors put into the code on purpose were all caught.
- The last program (`code/b4_run.py`) run from start to end for the first time, on invented answers and 12 industries: it runs.
- Pareto shape, computed a second way: 3.689 again.
- Two errors found and corrected, each with a test. First: for some firms the solution of the single-firm program went back and forth without settling, and the program returned it without a warning. The main chain does not use that step. Second: adoption moves in steps, and when a target fell inside a step the calibration could return a worse pair than the best one tried, without a warning. No figure above changed.

What **fell short:** no release of O*NET that was checked has the printed 18,939 tasks and 924 occupations. The nearest have 18,796 and 923.

## 5. What it does not do
- It does not compute the 23 and 60 percent, nor any other result of Sections 4.2 to 4.5.
- The equilibrium and the calibration were tested only on accounting rules and made-up answers, not against a printed result.
- When one automatable task is a tenth of a firm's work or more, the paper's printed conditions can hold at two points: little automation and much automation. The code keeps the first, even when the second pays more. Whether this happens with the authors' answers cannot be known without them. The program solves 2023 and 2035 from both ends and warns when they differ.
- It leaves out the aggregate elasticities (Figure 8), the version with industry-level fixed costs (Figure A8) and the authors' training experiment.

Points in the paper that a reader may want to ask the authors about:
- Figure 1 is drawn with the scale of labor productivity equal to 1. Its note says average productivity.
- Figure 3 shows logs of scale advantage up to about 45. Equation 5 keeps that log at or below zero.
- Page 27 gives a task with 1,520 classes and an error tolerance of 20.5 percent. Figure 2 has no point there.
- Page 27 gives a task with 9 classes and 0.1 percent. The printed equations give a cost of about 10^20. The costliest point drawn near that error rate is about 10^18.

## 6. Choices the paper does not state
All in `out/choices.tsv`. The main ones: the O*NET release (29.1), the number of firms per industry (Business Dynamics Statistics), the grid of firms (50 points), the weighting inside the 10 percent rule (by task weight), the size of an industry (employment, not wages), and the unit of labor (dollars of wages). Because the units behind the printed compute price and cost shifter are not stated, the code calibrates both again.

## 7. How to get the data
Business Dynamics Statistics 2022 and O*NET download by script. The OEWS file of May 2023 needs a browser. The authors' GPT-5 answers are not published: they would come from the authors, or from sending the questions again (577,060 paid calls by the paper's procedure). New answers would differ somewhat from the authors'. Addresses are in `inputs/SOURCES.tsv`. The repository holds no data.

## 8. How to run it
Python 3.11 with numpy 1.26, scipy 1.13, pandas 2.2, Pillow and openpyxl. From the folder `improved/`: `sh run_all.sh`, one to three minutes. It ends with a message that the answers are missing. With answers in `inputs/answers/`: `python3 code/b4_run.py`, an hour or more, by the time its first steps take.

## 9. Files
Everything is in `improved/`. `code/`: the programs, and `prompts.txt`, which says what to paste from the paper. `test/`: tests and their results. `out/`: checks and choices. `inputs/SOURCES.tsv`: addresses. The authors' prompts and figure images are not copied, and tables made from public files are written again by each run.
