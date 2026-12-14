"""R10-only harness for the unmodified private f993bfa worker."""
from round1.codec import check
from round5.worker import main
from round7.worker import Natural
from round8.center_graph import CenterGraph
from .binding import install


class Graph(CenterGraph):
    def __init__(self,runtime,variant,case):
        check(variant in ("r10_20261213","r10_20261214"),"invalid private role")
        self.target=variant
        # The R8 constructor sets up the same support, text, and DiT.
        # Install the new flow before the very first trace or capture.
        super().__init__(runtime,variant.replace("r10_","r8_"),case)
        check(self.variant==self.target,"incomplete research graph")

    def bake(self,case):
        self.variant=self.target
        self.delta=install(self.ad,int(self.target.split("_")[1]))
        super().bake(case)


class Worker(Natural):
    compiler=Graph


if __name__=="__main__":
    main(Worker)
