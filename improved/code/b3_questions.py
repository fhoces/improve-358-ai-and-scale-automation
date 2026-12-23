"""The questions to the language model (Appendix B.3), written as files, once its prompts are in code/prompts.txt. NOTHING IS SENT: no call is made by this script.

  python3 b3_questions.py count                    how many calls the paper's procedure takes, and the size of the text sent
  python3 b3_questions.py write <stage> <out.jsonl> [limit]     stage = type | vision | other
  python3 b3_questions.py read <stage> <answers.jsonl> <out.csv>   answers in the format of OpenAI batch results

stage type: the ten classifications of every task. stage vision: four questions, ten times, for the vision tasks.
stage other: frequency and time use, ten times, for all other tasks. The lists come from out/tasks.csv and out/vision.csv."""
import csv, json, os, random, re, sys
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL, DRAWS, SEED = "gpt-5", 10, 358
TYPES = ["robotics and physical automation", "analytical/predictive automation", "computer vision",
         "LLM or natural language processing automation", "other or miscellaneous"]
LENGTH = {"classify": 668, "vision freq": 338, "vision time": 356, "vision error": 432, "vision classes": 482, "other freq": 420, "other time": 439}      # characters of each prompt, for the count
VISION, OTHER = ("freq", "time", "error", "classes"), ("freq", "time")


def prompts():
    """The authors' prompts, from code/prompts.txt. They are not copied in this repository: the file says what to paste."""
    t = open(os.path.join(HERE, "code", "prompts.txt"), encoding="utf-8").read()
    p = {k.strip(): v.strip() for k, v in re.findall(r"^\[(.+?)\]\n(.*?)(?=^\[|\Z)", t, re.S | re.M)}
    empty = [k for k in LENGTH if p.get(k, "PASTE").startswith("PASTE")]
    if empty:
        sys.exit(f"STOP: paste the paper's prompts (Appendix B.3, pages A15 and A16) into code/prompts.txt. Still empty: {', '.join(empty)}")
    return p


def tasks():
    return list(csv.DictReader(open(os.path.join(HERE, "out", "tasks.csv"))))


def vision_ids():
    f = os.path.join(HERE, "out", "vision.csv")
    return {r["task_id"] for r in csv.DictReader(open(f)) if r["vision"] == "1"} if os.path.exists(f) else set()


def questions(stage):
    """One (id, text) at a time. The paper does not print how the task and occupation are put in: they go first, on their own lines."""
    rng, vis, text = random.Random(SEED), vision_ids(), prompts()
    for t in tasks():
        head = f"Occupation: {t['occupation']}\nTask: {t['task']}\n\n"
        if stage == "type":
            for k in range(DRAWS):
                o = TYPES[:]; rng.shuffle(o)
                yield f"type|{t['task_id']}|w|{k}", head + text["classify"].replace("{types}", "[" + "; ".join(o) + "]")
        elif (t["task_id"] in vis) == (stage == "vision"):
            for name in (VISION if stage == "vision" else OTHER):
                for k in range(DRAWS):
                    yield f"{stage}|{t['task_id']}|{name}|{k}", head + text[f"{stage} {name}"]


def read(stage, src, out):
    """Averages the usable answers. For stage type: a task is a vision task when all ten answers give vision at least one half."""
    got, bad = {}, 0
    for line in open(src):
        r = json.loads(line); _, task, name, k = r["custom_id"].split("|")
        try:
            s = r["response"]["body"]["choices"][0]["message"]["content"]
            if stage == "type":
                j = json.loads(re.search(r"\{.*\}", s, re.S).group(0))
                v = float(next(x for y, x in j.items() if "vision" in y.lower()))
            else:
                v = float(re.fullmatch(r"\s*([\d.,eE+-]+)\s*", s).group(1).replace(",", ""))
                assert v >= 0
        except Exception:
            bad += 1; continue
        got.setdefault(task, {}).setdefault(name, []).append(v)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        if stage == "type":
            w.writerow(["task_id", "vision", "answers", "mean_weight"])
            for t, d in got.items():
                w.writerow([t, int(len(d["w"]) == DRAWS and min(d["w"]) >= .5), len(d["w"]), sum(d["w"])/len(d["w"])])
        else:
            names = list(VISION if stage == "vision" else OTHER); w.writerow(["task_id"] + names)
            for t, d in got.items():
                if all(n in d for n in names):
                    w.writerow([t] + [sum(d[n])/len(d[n]) for n in names])
    print("unreadable answers:", bad)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "count":
        n = len(tasks()); head = sum(len(t["task"]) for t in tasks())/n + 40
        a = n*DRAWS; b = 659*4*DRAWS; c = (n - 659)*2*DRAWS
        chars = a*(head + LENGTH["classify"] + 160) + b*(head + sum(LENGTH[f"vision {n}"] for n in VISION)/4) + c*(head + sum(LENGTH[f"other {n}"] for n in OTHER)/2)
        print(f"calls: {a:,} to classify, {b:,} for 659 vision tasks, {c:,} for the others, {a+b+c:,} in all; about {chars/4/1e6:.0f} million tokens sent (4 characters each)")
        print("If a task leaves at its first answer below one half (one such answer already excludes it), the first stage falls to about 19,000 calls plus nine per remaining task.")
    elif what == "write":
        lim = int(sys.argv[4]) if len(sys.argv) > 4 else None
        with open(sys.argv[3], "w") as f:
            for i, (k, q) in enumerate(questions(sys.argv[2])):
                if lim and i >= lim:
                    break
                f.write(json.dumps(dict(custom_id=k, method="POST", url="/v1/chat/completions",
                        body=dict(model=MODEL, messages=[dict(role="user", content=q)]))) + "\n")
    elif what == "read":
        read(*sys.argv[2:5])
