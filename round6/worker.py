"""Research process only, with an unchanged history-origin exporter."""
from round5.worker import Prefix, main
from .graph import ReleaseGraph
from .text import parse


class Research(Prefix):
    compiler = ReleaseGraph
    planner = staticmethod(parse)


if __name__ == "__main__":
    main(Research)
