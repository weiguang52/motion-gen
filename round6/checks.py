"""Supplemental cases, including the same fixed 4-prefix wording crossover as R5."""
from round1.benchmark import SEEDS
from round1.codec import check
from round3.protocol import load_json
from round5.clean import project
from round5.extra import suite
from round5.stress import LOCK
from round5.crossover import GROUPS

PARAPHRASES = (
    ("canonical", "A person gets up from the floor and remains standing."),
    ("back", "A person stands back up and stays upright."),
    ("standing", "A person rises to standing."),
    ("feet", "A person gets to their feet."),
    ("upright", "The person returns to a standing position."),
    ("slow", "A person slowly stands up from the ground."),
)


def supplemental():
    rows, past, frozen = suite()
    check(frozen["checksum"] == LOCK and frozen == load_json(project()/"extra_frozen.json"),
          "independent probes changed")
    probes = []
    for key, text in PARAPHRASES:
        for group in GROUPS:
            for pid in group:
                for seed in SEEDS:
                    probes.append(dict(case_id=f"{pid}-r6{key}-{seed}", prefix_id=pid, seed=seed,
                                       condition="rise", action="stand", prompt=text, future_frames=180,
                                       probe="r6"+key))
    return dict(extra=rows, crossover=probes), past
