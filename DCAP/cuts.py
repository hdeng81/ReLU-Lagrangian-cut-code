import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
import copy
import Coef
import numpy.random as random


class TwoStageSIP():
    def __init__(self, instance, time_limit, tolerance):
        self.num_x = instance.num_x
        self.num_y = instance.num_y
        self.num_t = instance.num_t
        self.num_scen = instance.num_scen
        self.prob = instance.prob
        self.alpha = instance.alpha
        self.beta = instance.beta
        self.c = instance.c
        self.d = instance.d
        self.ubx = instance.ubx
        self.peny = instance.peny
        self.time_limit = time_limit
        self.ub = GRB.INFINITY
        self.lb = -GRB.INFINITY
        self.L = 0
        self.tolerance = tolerance



    # master problem
    def CreateMaster(self):
        self.master = gp.Model("Capacity Acquisition")
        self.master.setParam("OutputFlag", 0)
        self.master.setParam('TimeLimit', 60)
        self.x = {}
        for i in range(self.num_x):
            for t in range(self.num_t):
                self.x[i, t] = self.master.addVar(lb=0, ub=self.ubx, name="x"+str(i)+str(t))
        u = self.master.addVars(self.num_x, self.num_t, vtype=GRB.BINARY)
        self.theta = self.master.addVar(name="theta")
        self.master.addConstrs(self.x[i, t] <= u[i, t]*self.ubx for i in range(self.num_x) for t in range(self.num_t))
        self.master.setObjective(gp.quicksum(self.alpha[i,t]*self.x[i,t]+self.beta[i,t]*u[i,t]
                                             for i in range(self.num_x) for t in range(self.num_t)) +
                                 self.theta, GRB.MINIMIZE)
        self.master.update()









    def CreateRecourse(self):
        self.rc = gp.Model()
        self.rc.setParam('OutputFlag', 0)
        self.rc.setParam('TimeLimit', 60)
        self.rc_y = self.rc.addVars(self.num_x, self.num_y, self.num_t, vtype=GRB.BINARY)
        rc_y0 = self.rc.addVars(self.num_x, self.num_t, vtype=GRB.CONTINUOUS)
        for i in range(self.num_x):
            for t in range(self.num_t):
                self.rc.addLConstr(gp.quicksum(self.rc_y[i, j, t] for j in range(self.num_y))-rc_y0[i,t] <= 0,
                                   name="rc_constr" + str(i) + str(t))
        self.rc.addConstrs(gp.quicksum(self.rc_y[i, j, t] for i in range(self.num_x)) == 1
                            for j in range(self.num_y) for t in range(self.num_t))
        self.rc.setObjective(self.peny*gp.quicksum(rc_y0), GRB.MINIMIZE)
        self.rc.update()




    def CreateRel(self):
        self.rel = gp.Model()
        self.rel.setParam('OutputFlag', 0)
        self.rel_y = self.rel.addVars(self.num_x, self.num_y, self.num_t, lb=0, ub=1)
        rel_y0 = self.rel.addVars(self.num_x, self.num_t)
        rel_x = self.rel.addVars(self.num_x, self.num_t, lb=0, ub=self.ubx)
        for i in range(self.num_x):
            for t in range(self.num_t):
                self.rel.addLConstr(gp.quicksum(self.rel_y[i, j, t] for j in range(self.num_y))-rel_y0[i,t]-
                                   gp.quicksum(rel_x[i, tau] for tau in range(t + 1)) <= 0,
                                   name="rel_constr" + str(i) + str(t))
                self.rel.addLConstr(rel_x[i, t] == 0, name="local_copy" + str(i) + str(t))
        self.rel.addConstrs(gp.quicksum(self.rel_y[i, j, t] for i in range(self.num_x)) == 1
                            for j in range(self.num_y) for t in range(self.num_t))
        self.rel.setObjective(self.peny*gp.quicksum(rel_y0), GRB.MINIMIZE)
        self.rel.update()





    def CreateSB(self):
        self.sb = gp.Model()
        self.sb.setParam('OutputFlag', 0)
        self.sb.setParam('TimeLimit', 60)
        self.sb_y = self.sb.addVars(self.num_x, self.num_y, self.num_t, vtype=GRB.BINARY)
        sb_y0 = self.sb.addVars(self.num_x, self.num_t)
        self.sb_x = self.sb.addVars(self.num_x, self.num_t, lb=0, ub=self.ubx, vtype=GRB.INTEGER)
        for i in range(self.num_x):
            for t in range(self.num_t):
                self.sb.addLConstr(gp.quicksum(self.sb_y[i, j, t] for j in range(self.num_y)) - sb_y0[i, t] -
                                   gp.quicksum(self.sb_x[i, tau] for tau in range(t + 1)) <= 0,
                                   name="sb_constr" + str(i) + str(t))
        self.sb.addConstrs(gp.quicksum(self.sb_y[i, j, t] for i in range(self.num_x)) == 1
                            for j in range(self.num_y) for t in range(self.num_t))
        self.sb.setObjective(self.peny*gp.quicksum(sb_y0), GRB.MINIMIZE)
        self.sb.update()


    def CreateAug(self):
        self.aug = gp.Model()
        self.aug.setParam('OutputFlag', 0)
        self.aug.setParam('TimeLimit', 60)
        self.aug_y = self.aug.addVars(self.num_x, self.num_y, self.num_t, vtype=GRB.BINARY)
        aug_y0 = self.aug.addVars(self.num_x, self.num_t)
        self.aug_x = self.aug.addVars(self.num_x, self.num_t, lb=0, ub=self.ubx)
        self.aug_pos = self.aug.addVars(self.num_x, self.num_t, lb=0)
        self.aug_neg = self.aug.addVars(self.num_x, self.num_t, lb=0)
        for i in range(self.num_x):
            for t in range(self.num_t):
                self.aug.addLConstr(self.aug_pos[i, t] - self.aug_neg[i, t] - self.aug_x[i, t] == 0,
                                    name="dev_" + str(i) + str(t))
                self.aug.addLConstr(gp.quicksum(self.aug_y[i, j, t] for j in range(self.num_y)) - aug_y0[i, t] -
                                    gp.quicksum(self.aug_x[i, tau] for tau in range(t + 1)) <= 0,
                                    name="aug_constr" + str(i) + str(t))
        self.aug.addConstrs(gp.quicksum(self.aug_y[i, j, t] for i in range(self.num_x)) == 1
                            for j in range(self.num_y) for t in range(self.num_t))
        self.aug.setObjective(self.peny * gp.quicksum(aug_y0), GRB.MINIMIZE)
        self.aug.update()






    def CreateStrenLag(self):
        self.stren = gp.Model()
        self.stren.Params.OutputFlag = 0
        self.stren.Params.DualReductions = 0
        self.xi = self.stren.addVars(self.num_x, self.num_t, lb=0)
        self.zeta = self.stren.addVars(self.num_x, self.num_t, lb=0)

        self.alpha = self.stren.addVar(lb=0)
        self.beta = self.stren.addVars(self.num_x, self.num_t)
        gamma = self.stren.addVars(self.num_y, self.num_t, lb=-GRB.INFINITY)
        eta = self.stren.addVars(self.num_x, self.num_y, self.num_t, lb=-GRB.INFINITY, ub=0)
        phi = self.stren.addVars(self.num_x, self.num_t, lb=-GRB.INFINITY, ub=0)
        omega = self.stren.addVars(self.num_x, self.num_t, lb=-GRB.INFINITY, ub=0)
        self.tau = self.stren.addVars(self.num_x, self.num_t, lb=-GRB.INFINITY)
        self.kappa = self.stren.addVars(self.num_x, self.num_t)
        self.chi = self.stren.addVars(self.num_x, self.num_t)
        self.ell = self.stren.addVar(lb=0)

        self.stren.setObjective(gp.quicksum(self.xi) + gp.quicksum(self.zeta), GRB.MAXIMIZE)
        self.stren.addConstr(gp.quicksum(gamma) + gp.quicksum(eta) + self.ubx*gp.quicksum(phi) +
                             gp.quicksum(omega) >= 0, name="constr1")
        self.stren.addConstr(self.alpha + self.ell <= 1)
        self.stren.addConstrs(gp.quicksum(self.beta[i,s] for s in range(t,self.num_t))+phi[i,t]+self.tau[i,t] <= 0
                              for i in range(self.num_x) for t in range(self.num_t))
        self.stren.addConstrs(-self.peny*self.alpha+self.beta[i,t] <= 0 for i in range(self.num_x) for t in range(self.num_t))
        for i in range(self.num_x):
            for t in range(self.num_t):
                self.stren.addLConstr(-self.tau[i,t]-self.kappa[i,t] +self.xi[i,t] <= 0, name="pos_"+str(i)+str(t))
                self.stren.addLConstr(self.tau[i, t] - self.chi[i, t] +self.zeta[i, t] <= 0,
                                      name="neg_" + str(i) + str(t))
                self.stren.addLConstr(omega[i,t] <= 0, name="z_"+str(i)+str(t))
                for j in range(self.num_y):
                    self.stren.addLConstr(gamma[j,t]+eta[i,j,t] <= 0, name="y_"+str(i)+str(j)+str(t))
        self.stren.update()

        sub = gp.Model()
        sub.Params.OutputFlag = 0
        y = sub.addVars(self.num_x, self.num_y, self.num_t, vtype=GRB.BINARY)
        y0 = sub.addVars(self.num_x, self.num_t)
        x = sub.addVars(self.num_x, self.num_t, lb=0, ub=self.ubx, vtype=GRB.INTEGER)
        for i in range(self.num_x):
            for t in range(self.num_t):
                sub.addLConstr(gp.quicksum(y[i, j, t] for j in range(self.num_y)) - y0[i, t] -
                                    gp.quicksum(x[i, tau] for tau in range(t + 1)) <= 0,
                                    name="constr" + str(i) + str(t))
        sub.addConstrs(gp.quicksum(y[i, j, t] for i in range(self.num_x)) == 1
                            for j in range(self.num_y) for t in range(self.num_t))
        sub.setObjective(self.peny * gp.quicksum(y0), GRB.MINIMIZE)
        sub.update()
        self.lbs = []
        for s in range(self.num_scen):
            for i in range(self.num_x):
                for t in range(self.num_t):
                    constr = sub.getConstrByName("constr" + str(i) + str(t))
                    for j in range(self.num_y):
                        sub.chgCoeff(constr, y[i, j, t], self.d[s][j, t])
                        y[i, j, t].obj = self.c[s][i, j, t]

            sub.update()
            sub.optimize()
            self.lbs.append(sub.objVal)











    def SolveRecourse(self, x_input):
        rcQ = []
        for i in range(self.num_x):
            for t in range(self.num_t):
                self.rc.getConstrByName("rc_constr" + str(i) + str(t)).RHS = sum(x_input[i,tau] for tau in range(t+1))
        for s in range(self.num_scen):
            for i in range(self.num_x):
                for t in range(self.num_t):
                    constr = self.rc.getConstrByName("rc_constr" + str(i) + str(t))
                    for j in range(self.num_y):
                        self.rc.chgCoeff(constr, self.rc_y[i,j,t], self.d[s][j,t])
                        self.rc_y[i,j,t].obj = self.c[s][i,j,t]
            self.rc.update()
            self.rc.optimize()
            rcQ.append(self.rc.objVal)
        return rcQ





    def SolveBen(self, x_input):
        Q_LP = []
        pi_hat = []

        for i in range(self.num_x):
            for t in range(self.num_t):
                self.rel.getConstrByName("local_copy" + str(i) + str(t)).RHS = x_input[i,t]
        self.rel.update()
        for s in range(self.num_scen):
            for i in range(self.num_x):
                for t in range(self.num_t):
                    constr = self.rel.getConstrByName("rel_constr" + str(i) + str(t))
                    for j in range(self.num_y):
                        self.rel.chgCoeff(constr, self.rel_y[i, j, t], self.d[s][j, t])
                        self.rel_y[i, j, t].obj = self.c[s][i, j, t]

            self.rel.update()
            self.rel.optimize()
            Q_LP.append(self.rel.objVal)
            pi = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    pi[i,t] = self.rel.getConstrByName("local_copy" + str(i) + str(t)).pi
            pi_hat.append(pi)
        return Q_LP, pi_hat

    def SolveStrenLag(self, x_val, Q_val, rho):
        pi_pos = []
        pi_neg = []
        for s in range(self.num_scen):
            rho_pos = rho[s]
            rho_neg = rho[s]
            for i in range(self.num_x):
                for t in range(self.num_t):
                    self.aug.getConstrByName("dev_" + str(i) + str(t)).RHS = -x_val[i, t]
                    constr = self.aug.getConstrByName("aug_constr" + str(i) + str(t))
                    for j in range(self.num_y):
                        self.aug.chgCoeff(constr, self.aug_y[i, j, t], self.d[s][j, t])
                        self.aug_y[i, j, t].obj = self.c[s][i, j, t]
            rho_temp = 0
            for i in range(self.num_x):
                for t in range(self.num_t):
                    self.aug_pos[i, t].obj = rho_temp
                    self.aug_neg[i, t].obj = rho_neg
            self.aug.update()
            self.aug.optimize()

            if abs(Q_val[s] - self.aug.objVal) <= self.tolerance * max(1, abs(Q_val[s])):
                rho_pos = rho_temp
            else:
                while rho_pos - rho_temp >= 1:
                    mid = (rho_pos + rho_temp) / 2
                    for i in range(self.num_x):
                        for t in range(self.num_t):
                            self.aug_pos[i, t].obj = mid
                            self.aug_neg[i, t].obj = rho_neg
                    self.aug.update()
                    self.aug.optimize()
                    if abs(Q_val[s] - self.aug.objVal) <= self.tolerance * max(1, abs(Q_val[s])):
                        rho_pos = mid
                    else:
                        rho_temp = mid

            rho_temp = 0
            for i in range(self.num_x):
                for t in range(self.num_t):
                    self.aug_pos[i, t].obj = rho_pos
                    self.aug_neg[i, t].obj = rho_temp
            self.aug.update()
            self.aug.optimize()

            if abs(Q_val[s] - self.aug.objVal) <= self.tolerance * max(1, abs(Q_val[s])):
                rho_neg = rho_temp
            else:
                while rho_neg - rho_temp >= 1:
                    mid = (rho_neg + rho_temp) / 2
                    for i in range(self.num_x):
                        for t in range(self.num_t):
                            self.aug_pos[i, t].obj = rho_pos
                            self.aug_neg[i, t].obj = mid
                    self.aug.update()
                    self.aug.optimize()
                    if abs(Q_val[s] - self.aug.objVal) <= self.tolerance * max(1, abs(Q_val[s])):
                        rho_neg = mid
                    else:
                        rho_temp = mid
            # print(rho[s], rho_pos, rho_neg)
            constr1 = self.stren.getConstrByName("constr1")
            constr1.RHS = Q_val[s]
            self.stren.chgCoeff(constr1, self.ell, self.lbs[s])
            for i in range(self.num_x):
                for t in range(self.num_t):
                    self.xi[i, t].ub = rho_pos
                    self.zeta[i, t].ub = rho_neg
                    self.stren.chgCoeff(constr1, self.tau[i, t], x_val[i, t])
                    self.stren.chgCoeff(constr1, self.chi[i, t], -x_val[i, t])
                    self.stren.getConstrByName("pos_" + str(i) + str(t)).RHS = rho_pos
                    self.stren.getConstrByName("neg_" + str(i) + str(t)).RHS = rho_neg
                    self.stren.chgCoeff(self.stren.getConstrByName("z_" + str(i) + str(t)),
                                        self.kappa[i, t], self.ubx - x_val[i, t])
                    self.stren.chgCoeff(self.stren.getConstrByName("z_" + str(i) + str(t)),
                                        self.chi[i, t], -x_val[i, t])
                    for j in range(self.num_y):
                        self.stren.chgCoeff(self.stren.getConstrByName("y_" + str(i) + str(j) + str(t)),
                                            self.alpha, -self.c[s][i, j, t])
                        self.stren.chgCoeff(self.stren.getConstrByName("y_" + str(i) + str(j) + str(t)),
                                            self.beta[i, t], -self.d[s][j, t])

            self.stren.update()
            self.stren.optimize()
            pos = {}
            neg = {}
            if self.stren.status == 2:
                for i in range(self.num_x):
                    for t in range(self.num_t):
                        pos[i, t] = -rho_pos + self.xi[i, t].x
                        neg[i, t] = -rho_neg + self.zeta[i, t].x
            else:
                for i in range(self.num_x):
                    for t in range(self.num_t):
                        pos[i, t] = -rho_pos
                        neg[i, t] = -rho_neg
            pi_pos.append(pos)
            pi_neg.append(neg)
        return pi_pos, pi_neg







    def SolveSB(self, pi_hat):
        const = []
        for s in range(self.num_scen):
            for i in range(self.num_x):
                for t in range(self.num_t):
                    constr = self.sb.getConstrByName("sb_constr" + str(i) + str(t))
                    self.sb_x[i,t].obj = -pi_hat[s][i,t]
                    for j in range(self.num_y):
                        self.sb.chgCoeff(constr, self.sb_y[i,j,t], self.d[s][j,t])
                        self.sb_y[i, j, t].obj = self.c[s][i, j, t]
            self.sb.update()
            self.sb.optimize()
            const.append(self.sb.objVal)
        return const

    def FindRho(self, x_val, Q_val):
        rho_val = []
        for s in range(self.num_scen):
            rho = max(Q_val[s], 0)
            for i in range(self.num_x):
                for t in range(self.num_t):
                    self.aug_pos[i, t].obj = rho
                    self.aug_neg[i, t].obj = rho
                    self.aug.getConstrByName("dev_" + str(i) + str(t)).RHS = -x_val[i, t]
                    constr = self.aug.getConstrByName("aug_constr" + str(i) + str(t))
                    for j in range(self.num_y):
                        self.aug.chgCoeff(constr, self.aug_y[i, j, t], self.d[s][j, t])
                        self.aug_y[i, j, t].obj = self.c[s][i, j, t]
            self.aug.update()
            self.aug.optimize()

            while abs(self.aug.objVal - Q_val[s]) >= self.tolerance * max(1, abs(Q_val[s])):
                rho *= 2
                for i in range(self.num_x):
                    for t in range(self.num_t):
                        self.aug_pos[i, t].obj = rho
                        self.aug_neg[i, t].obj = rho
                self.aug.update()
                self.aug.optimize()

            rho_val.append(rho)
        return rho_val














    def Warm_Start(self):
        model = self.master.relax()
        model.optimize()
        self.lb = model.objVal
        x_val = {}
        for i in range(self.num_x):
            for t in range(self.num_t):
                x_val[i,t] = model.getVarByName("x"+str(i)+str(t)).X
        theta_val = model.getVarByName("theta").X
        Q_LP, pi = self.SolveBen(x_val)
        benders = {}
        for i in range(self.num_x):
            for t in range(self.num_t):
                benders[i, t] = np.average([pi[s][i,t] for s in range(self.num_scen)])
        Q = np.average(Q_LP)
        self.master.addLConstr(
            self.theta >= Q + gp.quicksum(benders[i,t] * (self.x[i,t] - x_val[i,t])
                                                         for i in range(self.num_x) for t in range(self.num_t)))
        self.ub = min(self.lb-theta_val+Q, self.ub)
        self.master.update()








    def AugLag(self):
        print("Augmented Lagrangian cut:")
        start = time.time()
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRel()

        while self.ub - self.lb >= 1e-3*self.lb and time.time()-start <= self.time_limit:
            self.Warm_Start()
            # print(self.lb, self.ub)


        self.ub = GRB.INFINITY
        while self.ub - self.lb >= 1e-3*self.lb and time.time()-start <= self.time_limit:
            self.master.optimize()
            x_val = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    x_val[i, t] = self.x[i, t].X
            theta_val = self.theta.X
            self.lb = self.master.objVal
            Q_LP, pi = self.SolveBen(x_val)
            benders = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    benders[i, t] = np.average([pi[s][i, t] for s in range(self.num_scen)])
            Q = np.average(Q_LP)
            self.master.addLConstr(
                self.theta >= Q + gp.quicksum(benders[i, t] * (self.x[i, t] - x_val[i, t])
                                              for i in range(self.num_x) for t in range(self.num_t)))
            self.ub = min(self.lb - theta_val + Q, self.ub)
            # print(self.lb, self.ub)

        self.ub = GRB.INFINITY
        self.CreateSB()
        self.CreateAug()
        iter = 0
        while self.ub - self.lb >= 1e-3*self.lb and time.time()-start <= self.time_limit:
            iter += 1
            self.master.optimize()
            x_val = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    x_val[i, t] = self.x[i, t].X
            theta_val = self.theta.X
            self.lb = self.master.objVal
            Q = self.SolveRecourse(x_val)
            rho = self.FindRho(x_val, Q)
            Q_hat = np.average(Q)

            pos = self.master.addVars(self.num_x, self.num_t)
            neg = self.master.addVars(self.num_x, self.num_t)
            z = self.master.addVars(self.num_x, self.num_t, vtype=GRB.BINARY)
            self.master.addConstrs(pos[i,t]-neg[i,t] == self.x[i,t]-x_val[i,t]
                                   for i in range(self.num_x) for t in range(self.num_t))
            self.master.addConstrs(pos[i,t] <= (self.ubx-x_val[i,t])*z[i,t]
                                   for i in range(self.num_x) for t in range(self.num_t))
            self.master.addConstrs(neg[i, t] <= x_val[i, t] * (1-z[i, t])
                                   for i in range(self.num_x) for t in range(self.num_t))
            self.master.addLConstr(self.theta >= Q_hat - np.average(rho)*(gp.quicksum(pos)+gp.quicksum(neg)))

            Q_LP, pi = self.SolveBen(x_val)
            benders = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    benders[i, t] = np.average([pi[s][i, t] for s in range(self.num_scen)])
            const = self.SolveSB(pi)
            c = np.average(const)
            self.master.addLConstr(
                self.theta >= c + gp.quicksum(benders[i, t] * self.x[i, t]
                                              for i in range(self.num_x) for t in range(self.num_t)))
            self.ub = min(self.lb - theta_val + Q_hat, self.ub)
            # print(self.lb, self.ub)


        end = time.time()
        print(self.lb, self.ub, iter, end-start)
        return self.lb, self.ub, iter, end-start





    def Lagrangian(self):
        print("ReLU Lagrangian cut:")
        self.feas = 0
        start = time.time()
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRel()
        while self.ub - self.lb >= self.tolerance*self.lb and time.time()-start <= self.time_limit:
            self.Warm_Start()


        self.ub = GRB.INFINITY
        while self.ub - self.lb >= self.tolerance*self.lb and time.time()-start <= self.time_limit:
            self.master.optimize()
            x_val = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    x_val[i, t] = self.x[i, t].X
            theta_val = self.theta.X
            self.lb = self.master.objVal
            Q_LP, pi = self.SolveBen(x_val)
            benders = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    benders[i, t] = np.average([pi[s][i, t] for s in range(self.num_scen)])
            Q = np.average(Q_LP)
            self.master.addLConstr(
                self.theta >= Q + gp.quicksum(benders[i, t] * (self.x[i, t] - x_val[i, t])
                                              for i in range(self.num_x) for t in range(self.num_t)))
            self.ub = min(self.lb - theta_val + Q, self.ub)


        self.ub = GRB.INFINITY
        self.CreateSB()
        self.CreateStrenLag()
        self.CreateAug()
        iter = 0

        while self.ub - self.lb >= self.tolerance*self.lb and time.time() - start <= self.time_limit:
            iter += 1
            self.master.optimize()
            x_val = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    x_val[i, t] = self.x[i, t].X
            theta_val = self.theta.X
            self.lb = self.master.objVal
            Q = self.SolveRecourse(x_val)
            Q_hat = np.average(Q)
            rho = self.FindRho(x_val, Q)
            pi_pos, pi_neg = self.SolveStrenLag(x_val, Q, rho)
            coef_pos = {}
            coef_neg = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    coef_pos[i,t] = np.average([pi_pos[s][i,t] for s in range(self.num_scen)])
                    coef_neg[i, t] = np.average([pi_neg[s][i, t] for s in range(self.num_scen)])
            pos = self.master.addVars(self.num_x, self.num_t)
            neg = self.master.addVars(self.num_x, self.num_t)
            z = self.master.addVars(self.num_x, self.num_t, vtype=GRB.BINARY)
            self.master.addConstrs(pos[i,t]-neg[i,t] == self.x[i,t]-x_val[i,t]
                                   for i in range(self.num_x) for t in range(self.num_t))
            self.master.addConstrs(pos[i,t] <= (self.ubx-x_val[i,t])*z[i,t]
                                   for i in range(self.num_x) for t in range(self.num_t))
            self.master.addConstrs(neg[i, t] <= x_val[i, t] * (1-z[i, t])
                                   for i in range(self.num_x) for t in range(self.num_t))
            self.master.addLConstr(self.theta >= Q_hat + gp.quicksum(coef_pos[i,t]*pos[i,t]+coef_neg[i,t]*neg[i,t]
                                   for i in range(self.num_x) for t in range(self.num_t)))

            Q_LP, pi = self.SolveBen(x_val)
            benders = {}
            for i in range(self.num_x):
                for t in range(self.num_t):
                    benders[i, t] = np.average([pi[s][i, t] for s in range(self.num_scen)])
            const = self.SolveSB(pi)
            c = np.average(const)
            self.master.addLConstr(
                self.theta >= c + gp.quicksum(benders[i, t] * self.x[i, t]
                                              for i in range(self.num_x) for t in range(self.num_t)))



            self.ub = min(self.lb - theta_val + Q_hat, self.ub)
            # print(self.ub, self.lb)


        end = time.time()
        return self.lb, self.ub, iter, end - start

































