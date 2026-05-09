import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
import copy
import numpy.random as random


class GenerateInstance():
    def __init__(self, job, bid_job, T, scen):
        self.scen = scen
        self.resource = 3
        self.T = T
        self.T0 = int(np.ceil(.25*T))
        self.job = job
        self.bid_job = bid_job
        self.p = np.random.randint(1, T+1, size=job)
        self.pb = np.random.randint(1, T+1, size=bid_job)
        self.rj = np.random.randint(1, 6, size=(job, self.resource))
        self.rjb = np.random.randint(1, 6, size=(bid_job, self.resource))
        self.expansion_cost = np.random.randint(10, 20, size=self.resource)
        self.M = (self.job+self.bid_job)*self.T
        self.res_cap = []
        for k in range(self.resource):
            rho = np.random.uniform(0.5, 1.2)
            self.res_cap.append(int((np.average(self.p)*np.average([self.rj[j, k] for j in range(job)])*job+
                                 0.75*np.average(self.pb)*np.average([self.rjb[j, k] for j in range(bid_job)])*bid_job)/
                                (self.T+self.T0)/rho))



        self.win_bid = np.random.binomial(size=(scen, bid_job), n=1, p=.75)


