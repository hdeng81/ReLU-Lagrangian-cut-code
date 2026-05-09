import time

import numpy as np
import random

from gurobipy import GRB



class SDDiP():
    def __init__(self, instance, sample_size, cut_type):
        self.mulsip = instance
        self.m = instance.m
        self.Nt = instance.Nt
        self.T = instance.T
        self.ub = instance.ub
        self.SolveRecourse = instance.SolveRecourse
        self.M = sample_size
        self.sample = None
        self.indices = None
        self.cum_b_hat = None
        self.cum_c_hat = None
        self.upperbound = GRB.INFINITY
        self.lowerbound = -GRB.INFINITY
        self.cut_type = cut_type

        if self.cut_type == 'B+L':
            self.backward = self.backward_Lshaped



        elif self.cut_type == 'B+R':
            self.mulsip.InitLag()
            self.backward = self.backward_Lagrangian



        elif self.cut_type == 'SB+L':
            self.backward = self.backward_SB_Lshaped




        elif self.cut_type == 'SB+R':
            self.mulsip.InitLag()
            self.backward = self.backward_SB_Lag

        elif self.cut_type == 'IB+L':
            self.mulsip.InitLag()
            self.mulsip.InitIB()
            self.backward = self.backward_IB_Lshaped


        elif self.cut_type == 'IB+R':
            self.mulsip.InitLag()
            self.mulsip.InitIB()
            self.backward = self.backward_IB_Lag









    def sample_scenarios(self):
        # Sample M scenarios
        self.sample = []
        for k in range(self.M):
            self.sample.append(np.random.randint(0, self.Nt, size=self.T))




    def forward(self):
        u = []
        self.cum_b_hat = []
        self.cum_c_hat = []
        for k in range(self.M):
            obj, cum_b, cum_c = self.mulsip.SolveSub(self.sample[k])
            self.cum_b_hat.append(cum_b)
            self.cum_c_hat.append(cum_c)
            u.append(obj)
        mu = np.average(u)
        sigma = np.std(u, ddof=1)
        self.lowerbound = mu-1.96*sigma/np.sqrt(self.M) #alpha = .05
        # print(mu, sigma, self.lowerbound)


        u_array = np.array(u)
        self.indices = np.argsort(u_array)[-self.M:]









    def backward_Lshaped(self):
        for t in range(self.T-1, 0, -1):
            for k in self.indices:
                Q_hat = []
                ben_b = []
                ben_c = []
                Q_LP = []
                for j in range(self.Nt):
                    Q_hat.append(self.SolveRecourse(t, j, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1]))
                    obj, C_b, C_c = self.mulsip.BendersCoef(t)
                    ben_b.append(C_b)
                    ben_c.append(C_c)
                    Q_LP.append(obj)
                self.mulsip.addLShaped(t-1, Q_hat, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1])
                self.mulsip.addCut(t-1, Q_LP, ben_b, ben_c, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1])


        self.mulsip.recourse[0].optimize()
        self.upperbound = min(self.upperbound, self.mulsip.recourse[0].objVal)
        # print(self.upperbound)




    def backward_Lagrangian(self):
        for t in range(self.T-1, 0, -1):
            for k in self.indices:
                Q_hat = []
                lag_b = []
                lag_c = []
                Q_LP = []
                ben_b = []
                ben_c = []
                for j in range(self.Nt):
                    Q = self.SolveRecourse(t, j, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1])
                    Q_hat.append(Q)
                    C_b, C_c = self.mulsip.strenLag(t-1, j, Q, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1])
                    lag_b.append(C_b)
                    lag_c.append(C_c)
                    Q, C_b, C_c,  = self.mulsip.BendersCoef(t)
                    ben_b.append(C_b)
                    ben_c.append(C_c)
                    Q_LP.append(Q)

                Q_hat, lag_b, lag_c = self.mulsip.addCut(t-1, Q_hat, lag_b, lag_c, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1])
                Q_LP, ben_b, ben_c = self.mulsip.addCut(t - 1, Q_LP, ben_b, ben_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t - 1])
                if t >= 2:
                     self.mulsip.update(t-2, Q_hat, lag_b, lag_c, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1])
                     self.mulsip.update(t - 2, Q_LP, ben_b, ben_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t - 1])

        self.mulsip.recourse[0].optimize()
        self.upperbound = min(self.upperbound, self.mulsip.recourse[0].objVal)
        # print(self.upperbound)





    def backward_SB_Lshaped(self):
        for t in range(self.T-1, 0, -1):
            for k in self.indices:
                Q_hat = []
                ben_b = []
                ben_c = []
                Const = []
                for j in range(self.Nt):
                    Q_hat.append(self.SolveRecourse(t, j, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1]))
                    Q_LP, C_b, C_c = self.mulsip.BendersCoef(t)
                    obj = self.mulsip.SBConst(t, C_b, C_c)
                    ben_b.append(C_b)
                    ben_c.append(C_c)
                    Const.append(obj)
                self.mulsip.addLShaped(t-1, Q_hat, self.cum_b_hat[k][t-1], self.cum_c_hat[k][t-1])
                self.mulsip.addSB(t-1, Const, ben_b, ben_c)

        self.mulsip.recourse[0].optimize()
        self.upperbound = min(self.upperbound, self.mulsip.recourse[0].objVal)
        # print(self.upperbound)



    def backward_SB_Lag(self):
        for t in range(self.T - 1, 0, -1):
            for k in self.indices:
                Q_hat = []
                lag_b = []
                lag_c = []
                const = []
                ben_b = []
                ben_c = []
                for j in range(self.Nt):
                    Q = self.SolveRecourse(t, j, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t - 1])
                    Q_hat.append(Q)
                    C_b, C_c = self.mulsip.strenLag(t - 1, j, Q, self.cum_b_hat[k][t - 1],
                                                        self.cum_c_hat[k][t - 1])
                    lag_b.append(C_b)
                    lag_c.append(C_c)
                    Q_LP, C_b, C_c = self.mulsip.BendersCoef(t)
                    obj = self.mulsip.SBConst(t, C_b, C_c)
                    ben_b.append(C_b)
                    ben_c.append(C_c)
                    const.append(obj)
                Q_hat, lag_b, lag_c = self.mulsip.addCut(t - 1, Q_hat, lag_b, lag_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t - 1])
                const, ben_b, ben_c = self.mulsip.addSB(t-1, const, ben_b, ben_c)
                if t >= 2:
                    self.mulsip.update(t - 2, Q_hat, lag_b, lag_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t - 1])
                    self.mulsip.SBupdate(t - 2, const, ben_b, ben_c)

        self.mulsip.recourse[0].optimize()
        self.upperbound = min(self.upperbound, self.mulsip.recourse[0].objVal)
        # print(self.upperbound)


    def backward_IB_Lshaped(self):
        for t in range(self.T - 1, 0, -1):
            for k in self.indices:
                Q_hat = []
                Q_LP = []
                ib_b = []
                ib_c = []
                for j in range(self.Nt):
                    Q_hat.append(self.SolveRecourse(t, j, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1]))
                    obj, C_b, C_c = self.mulsip.BendersCoef(t)
                    C_b, C_c = self.mulsip.impBen(t - 1, j, obj, C_b, C_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                    ib_b.append(C_b)
                    ib_c.append(C_c)
                    Q_LP.append(obj)

                Q, lshaped_b, lshaped_c = self.mulsip.addLShaped(t - 1, Q_hat, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                Q_LP, ib_b, ib_c = self.mulsip.addCut(t - 1, Q_LP, ib_b, ib_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])

                if t >= 2:
                    self.mulsip.update_ib(t - 2, Q, lshaped_b, lshaped_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                    self.mulsip.update_ib(t - 2, Q_LP, ib_b, ib_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])

        self.mulsip.recourse[0].optimize()
        self.upperbound = min(self.upperbound, self.mulsip.recourse[0].objVal)
        # print(self.upperbound)



    def backward_IB_Lag(self):
        for t in range(self.T-1, 0, -1):
            for k in self.indices:
                Q_hat = []
                lag_b = []
                lag_c = []
                Q_LP = []
                ib_b = []
                ib_c = []
                for j in range(self.Nt):
                    Q = self.SolveRecourse(t, j, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                    Q_hat.append(Q)
                    C_b, C_c = self.mulsip.strenLag(t - 1, j, Q, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                    lag_b.append(C_b)
                    lag_c.append(C_c)
                    obj, C_b, C_c = self.mulsip.BendersCoef(t)
                    C_b, C_c = self.mulsip.impBen(t - 1, j, obj, C_b, C_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                    ib_b.append(C_b)
                    ib_c.append(C_c)
                    Q_LP.append(obj)

                Q_hat, lag_b, lag_c = self.mulsip.addCut(t - 1, Q_hat, lag_b, lag_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                Q_LP, ib_b, ib_c = self.mulsip.addCut(t - 1, Q_LP, ib_b, ib_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                if t >= 2:
                    self.mulsip.update(t - 2, Q_hat, lag_b, lag_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                    self.mulsip.update(t - 2, Q_LP, ib_b, ib_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t-1])
                    self.mulsip.update_ib(t - 2, Q_hat, lag_b, lag_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t - 1])
                    self.mulsip.update_ib(t - 2, Q_LP, ib_b, ib_c, self.cum_b_hat[k][t - 1], self.cum_c_hat[k][t - 1])

        self.mulsip.recourse[0].optimize()
        self.upperbound = min(self.upperbound, self.mulsip.recourse[0].objVal)
        # print(self.upperbound)


    def LowerBound(self):
        np.random.seed(100)
        u = []
        for _ in range(1500):
            index = np.random.randint(0, self.Nt, size=self.T)
            obj, b, c = self.mulsip.SolveSub(index)
            u.append(obj)
        mu = np.average(u)
        sigma = np.std(u, ddof=1)
        self.lowerbound = mu - 1.96 * sigma / np.sqrt(100)
        del u
        print("statistical lower bound:", mu, sigma, self.lowerbound)








    def SolveSDDiP(self, time_limit):
        iter = 0
        start = time.time()
        self.upperbound = GRB.INFINITY


        if self.cut_type == 'B+L':
            backward = self.backward_Lshaped



        elif self.cut_type == 'B+R':
            backward = self.backward_Lagrangian



        elif self.cut_type == 'SB+L':
            backward = self.backward_SB_Lshaped




        elif self.cut_type == 'SB+R':
            backward = self.backward_SB_Lag

        elif self.cut_type == 'IB+L':
            backward = self.backward_IB_Lshaped

        elif self.cut_type == 'IB+R':
            backward = self.backward_IB_Lag




        while time.time() - start <= time_limit:
            self.sample_scenarios()
            self.forward()
            backward()
            iter += 1




        end = time.time()
        running_time = end - start
        self.LowerBound()
        print("lowerbound =", self.lowerbound, "upperbound =", self.upperbound,
              "# iter =", iter, "running time =", running_time)
        return self.T, self.Nt, self.M, self.lowerbound, self.upperbound, iter, running_time
































