import gurobipy as gp
from gurobipy import GRB
import numpy as np
import random
from scipy.stats import beta







class AirRev:
        num_odi = 4
        num_class = 2
        num_fare_class = 4
        m = num_odi * num_fare_class
        n = num_odi * num_class

        f_b = [500, 340, 200, 100] + [500, 340, 200, 100] + \
              [800, 540, 320, 160] + [800, 540, 320, 160]
        f_c = [f * 0.8 for f in f_b]



        Gamma = [0.15]*4 + [0.1]*8 + [0.05]*4

        A = np.zeros((4*2, 4*4))
        for l in range(4):
                A[2 * l, 4 * l + 0] = 1
                A[2 * l, 4 * l + 1] = 1
                A[2 * l + 1, 4 * l + 2] = 1
                A[2 * l + 1, 4 * l + 3] = 1




        R = [24, 136]*4

        B0 = [0]*4*4
        C0 = [0]*4*4





        p = [3.0, 3.0, 10.0+40/3, 22.0+30.0] +\
            [2.0, 2.0, 5.0+20/3, 11.0+15.0] +\
            [2.0, 2.0, 7.5+10.0, 16.5+22.5] +\
            [3.0, 3.0, 15.0+20.0, 33.0+45.0]
        g = [1.5, 1.5, 1.2, 1.0] * 4
        a = [12.0, 8.0, 6.0, 2.0]*4
        b = [1.5, 2.0, 2.0, 4.0]*4



        def GenerateScenario(self, total_days, num_intervals, N0, Nt):
                time_interval = np.arange(0, 1 + 1 / total_days, 1 / total_days)


                interval = [0]
                interval += random.sample(range(1, total_days - 1), num_intervals - 1)
                interval.append(total_days)
                interval.sort()
                self.d = {i: {t: {j: 0 for j in range(Nt)} for t in range(num_intervals)} for i in range(self.m)}

                for i in range(self.m):
                        demand = []
                        for k in range(N0):
                                cum_demand = np.random.gamma(self.p[i], self.g[i])
                                beta_dist = beta(self.a[i], self.b[i])
                                # sample beta distribution
                                demand_dist = [beta_dist.cdf(i) for i in time_interval]
                                sample_demand = []
                                for t in range(num_intervals):
                                        sample_demand.append(
                                                (demand_dist[interval[t + 1]] - demand_dist[interval[t]]) * cum_demand)
                                demand.append(sample_demand)
                        for t in range(num_intervals):
                                select = random.sample(range(N0), Nt)
                                for j in range(Nt):
                                        self.d[i][t][j] = round(demand[select[j]][t])
                # d = [iti i][stage t][sample j]

















