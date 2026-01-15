import numpy as np

class RolloutBuffer:
    def __init__(self):
        self.obs, self.act, self.rew = [], [], []
        self.val, self.logp, self.done = [], [], []

    def store(self, o, a, r, v, lp, d):
        self.obs.append(o)
        self.act.append(a)
        self.rew.append(r)
        self.val.append(v)
        self.logp.append(lp)
        self.done.append(d)

    def clear(self):
        self.__init__()
