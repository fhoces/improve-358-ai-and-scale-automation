#!/bin/sh
# Every step that runs today, in order. Stops at the first error. About three minutes.
set -e
cd "$(dirname "$0")"
python3 test/test_firm.py > test/test_firm_result.txt
python3 code/b1_firm_sizes.py
python3 code/b2_weights.py
python3 -W ignore code/check_figure1.py > out/check_figure1.txt
python3 code/check_figure2.py > out/check_figure2.txt
python3 code/b3_questions.py count > out/questions_count.txt
{ echo "MADE UP, FOR EXECUTION ONLY: invented answers, no number is reported."; python3 -W ignore test/test_chain.py; } > test/RESULT.txt
{ echo "MADE UP, FOR EXECUTION ONLY: invented economies, no number is reported."; python3 -W ignore test/test_equilibrium_twice.py; } > test/RESULT_equilibrium.txt
python3 code/b4_run.py || true      # stops: the language model's answers were never published
