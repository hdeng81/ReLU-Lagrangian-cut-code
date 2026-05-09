import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
import copy
import numpy.random as random

class GenerateInstance():
    def __init__(self, num_x, num_y, num_scen):
        self.num_x = num_x
        self.num_y = num_y
        self.num_scen = num_scen
        self.ubx = self.num_x/3
        self.c = random.randint(40, 80, size=self.num_x)
        self.peny = [1000] * self.num_x
        self.q = random.randint(0, 25, size=(self.num_y, self.num_x))
        self.u = 50
        self.h = {}
        for i in range(self.num_scen):
            self.h[i] = random.binomial(1, .7, size=self.num_y)

    def save(self, filename):
        """
        Save instance to a compressed .npz file.
        """
        h_array = np.array([self.h[i] for i in range(self.num_scen)])

        np.savez_compressed(
            filename,
            num_x=self.num_x,
            num_y=self.num_y,
            num_scen=self.num_scen,
            ubx=self.ubx,
            c=self.c,
            peny=self.peny,
            q=self.q,
            u=self.u,
            h=h_array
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
        obj.num_scen = int(data["num_scen"])
        obj.ubx = float(data["ubx"])
        obj.c = data["c"]
        obj.peny = data["peny"]
        obj.q = data["q"]
        obj.u = int(data["u"])

        h_array = data["h"]
        obj.h = {i: h_array[i] for i in range(obj.num_scen)}

        return obj



