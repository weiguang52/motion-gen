"""Offline-only protocol bridge. Identical history origin and frame contract to R7."""
from round5.worker import main
from round7.worker import Natural
from .graph import Graph


class Research(Natural):
    compiler=Graph


if __name__=="__main__":
    main(Research)
