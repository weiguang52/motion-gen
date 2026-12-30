"""Pre-registered semantic generalization challenge. No model calls or prior predictions."""
import argparse
from collections import Counter, defaultdict
import re

from round1.codec import check
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.clean import digest
from round7.field import parse
from round3.intent import EXPRESS
from .inventory import index, canonical, snapshot
from .paths import root, code

# Human criteria refer to visible trajectories only. No fingers, objects, sound,
# facial animation, or external supports are assumed. No score derived from height.
TASKS = (
    ("comb", "右手梳头", "右手到发顶，沿头部右侧向下梳理。", r"hair|comb(?:s|ed|ing)?\b|braid|ponytail|scalp|shampoo|groom",
     "combs their hair down the right side with their right hand",
     "uses their right hand to brush their hair from the crown toward the right ear"),
    ("scarf", "绕上围巾", "双手靠近颈侧，绕颈后把两端向胸前拉下。", r"scarf|scarves|wrap\w* .*neck|necklace|tie\w* .*neck",
     "wraps an imaginary scarf around the neck and pulls both ends down",
     "uses both hands to drape a scarf around the neck and tug the ends down in front"),
    ("zip", "拉上外套拉链", "一手在衣摆附近固定，另一手沿身体中线向上拉。", r"zip|button|fasten|jacke|coat|hoodie|shirt|sweater|blouse|lapel",
     "steadies their jacket with the left hand and zips it up with the right",
     "holds the hem with their left hand and pulls an imaginary zipper up the chest with the right hand"),
    ("phones", "双手戴耳机", "两手分开，从前上方向两耳靠近，同时在耳侧停留。", r"earphone|headphone|earbud|headset|earmuff|(?:two|both) .*ears|cover\w* .*ears",
     "puts on headphones using both hands",
     "lifts an imaginary headset with both hands and fits it over the ears"),
    ("dental", "右手刷牙", "右手到嘴边，在牙齿高度短距离往复。", r"teeth|tooth|dental|floss|brush\w* .*mouth",
     "brushes their teeth with their right hand",
     "moves an imaginary toothbrush back and forth at the mouth with the right hand"),
    ("cough", "向右肘弯咳嗽", "右臂屈肘靠近脸，头短促地朝肘内侧低下。", r"cough|sneez|(?:elbow.*(?:face|mouth|nose)|(?:face|mouth|nose).*elbow)",
     "coughs into the crook of their right elbow",
     "raises the bent right arm and dips the face into the elbow to cough"),
    ("sleep", "合手靠左脸装睡", "双手合在左脸侧，头向左倾靠住手并停留。", r"sleep|nap\b|pillow|doz(?:e|ing)|cheek|(?:rest|lean)\w* .*head.*hand|head.*(?:rest|lean)\w* .*hand",
     "rests their left cheek on both hands as if asleep",
     "places both hands together beside the left ear and tilts the head onto them to mime sleeping"),
    ("nose", "左手捏住鼻子", "左手到鼻前短暂停住再放下，只看位置与时序。", r"nose|nostril|pinch|smell",
     "pinches their nose briefly with the left hand and lets go",
     "brings the left hand up to hold the nose for a moment and lowers it again"),
    ("towel", "双手拧毛巾", "双手在身前保持小间距，前臂和手腕有相对扭转。", r"towel|wring|laundry|squeez|twist\w* .*(?:wrist|palm|cloth)|wrist\w* .*twist",
     "wrings out a wet towel with both hands",
     "twists an imaginary cloth in opposite directions with both hands in front"),
    ("piano", "双手弹琴", "双手在身前近水平处，横移并有细小起落。", r"piano|keyboard|keys\b|typing|synthesi|keyboar",
     "plays an imaginary piano with both hands",
     "moves both hands across piano keys while playing a tune"),
    ("drums", "左右手交替打鼓", "左右前臂交替向下击打，再交替抬起。", r"drum|percuss|(?:hit|beat)\w* .*(?:stick|mallet)|stick\w* .*(?:hit|beat)",
     "plays the drums by alternating the left and right hands",
     "strikes an imaginary drum with each hand in turn"),
    ("flute", "模拟横吹长笛", "双手偏右，一手近嘴，另一手沿横向持笛。", r"flute|wind instrument|recorder|clarinet|pipe\b|harmonica|whistl",
     "plays an imaginary flute held out to the right",
     "brings both hands to the mouth and holds a flute sideways to the right"),
)


def check_families(vocabulary, tasks=TASKS):
    blocked = {}
    for k, _, _, terms, a, b in tasks:
        exp = re.compile(r"\b(?:"+terms+r")")
        matches = [v for v in vocabulary if exp.search(v) or canonical(a) in v or canonical(b) in v]
        if matches:
            blocked[k] = len(matches)
    check(not blocked, f"reserved action already represented {blocked}")
    check(10 <= len(tasks) <= 15 and len({r[0] for r in tasks}) == len(tasks), "OOD coverage")


def design():
    vocab, source = snapshot(*index())
    check_families(vocab)
    sets, past = datasets()
    groups = defaultdict(set)
    for r in sets["primary"]:
        if r["prefix_id"]:
            groups[r["group"]].add(r["prefix_id"])
    check(len(groups) == 8 and all(len(v) == 5 for v in groups.values()), "held sources missing")
    order = sorted(groups)
    rows = []
    for j, (category, cn, criterion, _, a, b) in enumerate(TASKS):
        for i, group in enumerate(order):
            # One history per group per action, each wording × length in two
            # groups. Rotate the allocation between actions (no score selection).
            pid = sorted(groups[group])[(i+j) % 5]
            form, long = divmod((i+j) % 4, 2)
            text = "A person "+(a, b)[form]+"."
            plan = parse(text, past[pid]["joints"])
            check(plan.kind == EXPRESS and plan.state == 2 and canonical(plan.text) not in vocab,
                  "wrong OOD route or language")
            rows.append(dict(case_id=f"G{len(rows)+1:03d}", group=i, prefix_id=pid, action=category,
                             chinese=cn, rubric=criterion, prompt=text, form=form, condition="express",
                             seed=4150301+101*j+19*i, future_frames=(90, 180)[long]))
    check(len({r["seed"] for r in rows}) == len(rows) and
          set(Counter((r["action"], r["form"], r["future_frames"]) for r in rows).values()) == {2},
          "unbalanced generation plan")
    return dict(rows=rows, source=source, plan=digest(rows), families=digest(TASKS),
                spec=code("inventory", "challenge"), protocol="r11-pair-v1")


def frozen():
    data = load_json(root()/"challenge.json")
    check(data == design(), "challenge changed")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    if p.parse_args().freeze:
        file = root()/"challenge.json"
        check(not file.exists(), "never overwrite the OOD plan")
        write(file, design())
    doc = frozen()
    print("OOD_LOCKED", len(TASKS), len(doc["rows"]), doc["source"]["size"], doc["plan"])
