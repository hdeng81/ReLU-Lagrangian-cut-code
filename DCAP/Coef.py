import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
import copy
import numpy.random as random

class GenerateInstance():
    def __init__(self, num_x, num_y, num_t, num_scen):
        self.num_x = num_x
        self.num_y = num_y
        self.num_t = num_t
        self.num_scen = num_scen
        self.prob = [1/self.num_scen]*self.num_scen
        self.alpha = random.randint(20, 40, size=(self.num_x, self.num_t))
        self.beta = random.randint(50, 70, size=(self.num_x, self.num_t))

        self.q = random.randint(0, 25, size=(self.num_y, self.num_x))
        self.u = 50
        self.c = {}
        self.d = {}
        for s in range(self.num_scen):
            self.c[s] = random.randint(40, 80, size=(self.num_x, self.num_y, self.num_t))
            self.d[s] = random.randint(1, 10, size=(self.num_y, self.num_t))

        self.ubx = 10
        self.peny = 1000

    def save(self, filename):
        """
        Save instance to a compressed .npz file.
        """
        c_array = np.array([self.c[s] for s in range(self.num_scen)])
        d_array = np.array([self.d[s] for s in range(self.num_scen)])

        np.savez_compressed(
            filename,
            num_x=self.num_x,
            num_y=self.num_y,
            num_t=self.num_t,
            num_scen=self.num_scen,
            prob=np.array(self.prob),
            alpha=self.alpha,
            beta=self.beta,
            q=self.q,
            u=self.u,
            c=c_array,
            d=d_array,
            ubx=self.ubx,
            peny=self.peny
        )

    @classmethod
    def load(cls, filename):
        """
        Load instance from a .npz file and return a GenerateInstance object.
        """
        data = np.load(filename, allow_pickle=True)

        obj = cls.__new__(cls)
        obj.num_x = int(data["num_x"])
        obj.num_y = int(data["num_y"])
        obj.num_t = int(data["num_t"])
        obj.num_scen = int(data["num_scen"])
        obj.prob = data["prob"].tolist()
        obj.alpha = data["alpha"]
        obj.beta = data["beta"]
        obj.q = data["q"]
        obj.u = int(data["u"])
        obj.ubx = int(data["ubx"])
        obj.peny = float(data["peny"])

        c_array = data["c"]
        d_array = data["d"]
        obj.c = {s: c_array[s] for s in range(obj.num_scen)}
        obj.d = {s: d_array[s] for s in range(obj.num_scen)}

        return obj


