import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
import copy
import numpy.random as random


class TwoStageSIP():
    def __init__(self, instance, time_limit, tolerance):
        self.T = instance.T
        self.T0 = instance.T0
        self.num_job = instance.job
        self.num_bid_job = instance.bid_job
        self.num_res = instance.resource
        self.p = instance.p
        self.pb = instance.pb
        self.rj = instance.rj
        self.rjb = instance.rjb
        self.b = instance.expansion_cost
        self.R = instance.res_cap
        self.win_bid = instance.win_bid
        self.M = instance.M
        self.num_scen = instance.scen
        self.time_limit = time_limit
        self.tolerance = tolerance
        self.ub = GRB.INFINITY
        self.lb = -GRB.INFINITY
        self.L = 0



    # master problem
    def CreateMaster(self):
        self.master = gp.Model("job scheduling")
        self.master.Params.OutputFlag = 0
        self.x = {}
        for j in range(self.num_job):
            self.x[j] = []
            for t in range(self.T-self.p[j]+1):
                self.x[j].append(self.master.addVar(vtype=GRB.BINARY, name="x"+str(j)+","+str(t)))
        z = self.master.addVars(self.T0, self.num_res, vtype=GRB.BINARY)
        self.theta = self.master.addVar(name="theta")

        self.master.addConstrs(gp.quicksum(self.x[j]) == 1 for j in range(self.num_job))
        self.master.addConstrs(gp.quicksum(self.rj[j, k]*self.x[j][s] for j in range(self.num_job)
                                           for s in range(max(0, t-self.p[j]+1), min(t+1, self.T-self.p[j]+1)))
                               - self.M*z[t, k] <= self.R[k] for t in range(self.T0) for k in range(self.num_res))

        self.master.setObjective(gp.quicksum((t+self.p[j])*self.x[j][t] for j in range(self.num_job)
                                             for t in range(self.T-self.p[j]+1)) +
                                 gp.quicksum(self.b[k]*z[t, k] for k in range(self.num_res) for t in range(self.T0)) +
                                 self.theta, GRB.MINIMIZE)
        self.master.update()
        self.master.optimize()








    def CreateRecourse(self):
        self.rc = gp.Model()
        self.rc.Params.OutputFlag = 0
        y = {}
        for j in range(self.num_bid_job):
            y[j] = self.rc.addVars(range(self.T0, self.T0+self.T-self.pb[j]+1), vtype=GRB.BINARY)
        u = self.rc.addVars(range(self.T0, self.T+self.T0), range(self.num_res), vtype=GRB.BINARY)
        for j in range(self.num_bid_job):
            self.rc.addConstr(gp.quicksum(y[j]) == 1, name="bid"+str(j))
        for k in range(self.num_res):
            for t in range(self.T0, self.T+self.T0):
                self.rc.addConstr(
                    gp.quicksum(self.rjb[j, k]*y[j][s] for j in range(self.num_bid_job)
                                              for s in range(max(self.T0, t-self.pb[j]+1), min(t+1, self.T0+self.T-self.pb[j]+1)))
                                  - self.M*u[t, k] <= 0, name="resouce_constr"+str(k)+","+str(t))
        self.rc.setObjective(gp.quicksum((t + self.pb[j]) * y[j][t] for j in range(self.num_bid_job)
                                             for t in range(self.T0, self.T0+self.T-self.pb[j]+1)) +
                                 gp.quicksum(self.b[k] * u[t, k] for k in range(self.num_res)
                                     for t in range(self.T0, self.T0+self.T)), GRB.MINIMIZE)
        self.rc.update()


    def CreateRelax(self):
        self.rel = gp.Model()
        self.rel.Params.OutputFlag = 0
        rel_x = {}
        for j in range(self.num_job):
            rel_x[j] = self.rel.addVars(range(self.T - self.p[j] + 1), lb=0, ub=1)
        rel_y = {}
        for j in range(self.num_bid_job):
            rel_y[j] = self.rel.addVars(range(self.T0, self.T0 + self.T - self.pb[j] + 1), lb=0, ub=1)
        rel_u = self.rel.addVars(range(self.T0, self.T + self.T0), range(self.num_res), lb=0, ub=1)

        self.rel.addConstrs(gp.quicksum(rel_x[j]) == 1 for j in range(self.num_job))
        for j in range(self.num_bid_job):
            self.rel.addConstr(gp.quicksum(rel_y[j]) == 1, name="rel_bid" + str(j))
        self.rel.addConstrs(gp.quicksum(self.rjb[j, k] * rel_y[j][s] for j in range(self.num_bid_job)
                            for s in range(max(self.T0, t - self.pb[j] + 1), min(t + 1, self.T0 + self.T - self.pb[j] + 1))) +
                            gp.quicksum(self.rj[j, k] * rel_x[j][s] for j in range(self.num_job)
                            for s in range(max(0, t - self.p[j] + 1), min(t+1, self.T - self.p[j] +1)))
                            - self.M*rel_u[t, k] <= self.R[k]
                            for k in range(self.num_res) for t in range(self.T0, self.T0+self.T))
        for j in range(self.num_job):
            for t in range(self.T - self.p[j] + 1):
                self.rel.addConstr(rel_x[j][t] == 0, name="local_copy"+str(j)+","+str(t))
        self.rel.setObjective(gp.quicksum((t + self.pb[j]) * rel_y[j][t] for j in range(self.num_bid_job)
                                         for t in range(self.T0, self.T0 + self.T - self.pb[j] + 1)) +
                             gp.quicksum(self.b[k] * rel_u[t, k] for k in range(self.num_res)
                                         for t in range(self.T0, self.T0 + self.T)), GRB.MINIMIZE)
        self.rel.update()






    def CreateSB(self):
        self.sb = gp.Model()
        self.sb.Params.OutputFlag = 0
        sb_x = {}
        for j in range(self.num_job):
            for t in range(self.T - self.p[j] + 1):
                sb_x[j, t] = self.sb.addVar(vtype=GRB.BINARY, name="sb_x"+str(j)+","+str(t))
        sb_y = {}
        for j in range(self.num_bid_job):
            sb_y[j] = self.sb.addVars(range(self.T0, self.T0 + self.T - self.pb[j] + 1), vtype=GRB.BINARY)
        sb_u = self.sb.addVars(range(self.T0, self.T + self.T0), range(self.num_res), vtype=GRB.BINARY)

        self.sb.addConstrs(gp.quicksum(sb_x[j, t] for t in range(self.T - self.p[j] + 1)) == 1 for j in range(self.num_job))
        for j in range(self.num_bid_job):
            self.sb.addConstr(gp.quicksum(sb_y[j]) == 1, name="sb_bid" + str(j))
        self.sb.addConstrs(gp.quicksum(self.rjb[j, k] * sb_y[j][s] for j in range(self.num_bid_job)
                                        for s in range(max(self.T0, t - self.pb[j] + 1),
                                                       min(t + 1, self.T0 + self.T - self.pb[j] + 1))) +
                            gp.quicksum(self.rj[j, k] * sb_x[j, s] for j in range(self.num_job)
                                        for s in range(max(0, t - self.p[j] + 1), min(t + 1, self.T - self.p[j] + 1)))
                            - self.M*sb_u[t, k] <= self.R[k]
                            for k in range(self.num_res) for t in range(self.T0, self.T0 + self.T))
        self.sb.setObjective(gp.quicksum((t + self.pb[j]) * sb_y[j][t] for j in range(self.num_bid_job)
                                          for t in range(self.T0, self.T0 + self.T - self.pb[j] + 1)) +
                              gp.quicksum(self.b[k] * sb_u[t, k] for k in range(self.num_res)
                                          for t in range(self.T0, self.T0 + self.T)), GRB.MINIMIZE)
        self.sb.update()














    def CreateLag(self, num_group):
        group_size = int(self.num_scen / num_group)
        self.stren = gp.Model()
        self.stren.Params.OutputFlag = 0
        self.xi = {}
        for j in range(self.num_job):
            self.xi[j] = self.stren.addVars(range(self.T - self.p[j] + 1), lb=0)
        alpha = self.stren.addVars(range(self.num_job), lb=-GRB.INFINITY)
        self.beta = self.stren.addVars(range(group_size), range(self.num_bid_job), lb=-GRB.INFINITY)
        self.rho = self.stren.addVar(lb=0)
        omega = {}
        for j in range(self.num_job):
            omega[j] = self.stren.addVars(range(self.T - self.p[j] + 1), lb=-GRB.INFINITY, ub=0)
        gamma = {}
        kappa = {}
        tau = {}
        for scen in range(group_size):
            gamma[scen] = self.stren.addVars(range(self.T0, self.T0 + self.T), range(self.num_res), lb=-GRB.INFINITY, ub=0)
            kappa[scen] = self.stren.addVars(range(self.T0, self.T + self.T0), range(self.num_res), lb=-GRB.INFINITY, ub=0)
            for j in range(self.num_bid_job):
                tau[scen, j] = self.stren.addVars(range(self.T0, self.T0 + self.T - self.pb[j] + 1), lb=-GRB.INFINITY, ub=0)
        self.ell = self.stren.addVars(range(group_size), lb=0)
        self.stren.addConstr(gp.quicksum(alpha) + gp.quicksum(gp.quicksum(omega[j]) for j in range(self.num_job))+
                               gp.quicksum(gp.quicksum(self.R[k] * gamma[scen][t, k] for k in range(self.num_res)
                                           for t in range(self.T0, self.T0 + self.T)) +
                               gp.quicksum(gp.quicksum(tau[scen,j]) for j in range(self.num_bid_job)) +
                               gp.quicksum(kappa[scen]) for scen in range(group_size))
                             >= 0, name="opt_cond")
        for j in range(self.num_job):
            for s in range(self.T - self.p[j] + 1):
                self.stren.addConstr(alpha[j] + gp.quicksum(self.rj[j, k] * gamma[scen][t, k] for k in range(self.num_res)
                                                            for t in range(max(self.T0, s), s + self.p[j])
                                                            for scen in range(group_size))
                                     + omega[j][s] <= 0, name="stren_x" + str(j) + "," + str(s))
        self.stren.addConstrs(self.beta[scen, j] + gp.quicksum(self.rjb[j, k] * gamma[scen][t, k] for k in range(self.num_res)
                                                         for t in range(s, s + self.pb[j]))
                              + tau[scen,j][s] + (s + self.pb[j]) * self.ell[scen] <= (s + self.pb[j])/group_size for j in
                              range(self.num_bid_job)
                              for s in range(self.T0, self.T0 + self.T - self.pb[j] + 1) for scen in range(group_size))
        self.stren.addConstrs(
            -self.M * gamma[scen][t, k] + kappa[scen][t, k] + self.b[k] * self.ell[scen] <= self.b[k]/group_size for k in range(self.num_res)
            for t in range(self.T0, self.T + self.T0) for scen in range(group_size))
        self.stren.setObjective(gp.quicksum(self.xi[j][t] for j in range(self.num_job)
                                            for t in range(0, self.T - self.p[j] + 1))
                                , GRB.MAXIMIZE)
        self.stren.update()

        sub = gp.Model()
        sub.Params.OutputFlag = 0
        x = {}
        for j in range(self.num_job):
            x[j] = sub.addVars(range(self.T - self.p[j] + 1), vtype=GRB.BINARY)
        y = {}
        for j in range(self.num_bid_job):
            y[j] = sub.addVars(range(self.T0, self.T0 + self.T - self.pb[j] + 1), vtype=GRB.BINARY)
        u = sub.addVars(range(self.T0, self.T + self.T0), range(self.num_res), vtype=GRB.BINARY)
        for j in range(self.num_bid_job):
            sub.addConstr(gp.quicksum(y[j]) == 1, name="sub_bid_" + str(j))
        sub.addConstrs(gp.quicksum(x[j]) == 1 for j in range(self.num_job))
        sub.addConstrs(gp.quicksum(self.rjb[j, k] * y[j][s] for j in range(self.num_bid_job)
                                   for s in range(max(self.T0, t - self.pb[j] + 1),
                                                  min(t + 1, self.T0 + self.T - self.pb[j] + 1))) +
                       gp.quicksum(self.rj[j, k] * x[j][s] for j in range(self.num_job)
                                   for s in range(max(0, t - self.p[j] + 1),
                                                  min(t + 1, self.T - self.p[j] + 1))) -
                       self.M * u[t, k] <= self.R[k] for k in range(self.num_res)
                       for t in range(self.T0, self.T + self.T0))
        sub.setObjective(gp.quicksum((t + self.pb[j]) * y[j][t] for j in range(self.num_bid_job)
                                     for t in range(self.T0, self.T0 + self.T - self.pb[j] + 1)) +
                         gp.quicksum(self.b[k] * u[t, k] for k in range(self.num_res)
                                     for t in range(self.T0, self.T0 + self.T)), GRB.MINIMIZE)
        sub.update()
        self.lbs = []
        for scen in range(self.num_scen):
            for j in range(self.num_bid_job):
                sub.getConstrByName("sub_bid_" + str(j)).RHS = self.win_bid[scen, j]
            sub.update()
            sub.optimize()
            self.lbs.append(sub.objVal)











    def SolveRecourse(self, x_input):
        rcQ = []
        for t in range(self.T0, self.T + self.T0):
            for k in range(self.num_res):
                self.rc.getConstrByName("resouce_constr" + str(k) + "," + str(t)).RHS = \
                self.R[k]-sum(self.rj[j][k]*x_input[j][s] for j in range(self.num_job) \
                for s in range(max(0, t - self.p[j] +1), min(t+1, self.T - self.p[j] +1)))
        for scen in range(self.num_scen):
            for j in range(self.num_bid_job):
                self.rc.getConstrByName("bid"+str(j)).RHS = self.win_bid[scen, j]
            self.rc.update()
            self.rc.optimize()
            rcQ.append(self.rc.objVal)
        return rcQ












    def SolveLag(self, pi_hat, x_val, Q_val, num_group):
        group_size = int(self.num_scen / num_group)
        pi = []
        for group in range(num_group):
            opt_cond = self.stren.getConstrByName("opt_cond")
            opt_cond.RHS = Q_val[group] - sum(pi_hat[group][j, t] * x_val[j][t] for j in range(self.num_job) \
                               for t in range(self.T - self.p[j] + 1))
            self.stren.chgCoeff(opt_cond, self.rho,
                               2- sum(x_val[j][t] for j in range(self.num_job) for t in
                                    range(self.T - self.p[j] + 1)))
            for j in range(self.num_job):
                for t in range(self.T - self.p[j] + 1):
                    self.xi[j][t].ub = Q_val[group]-self.L
                    self.stren.chgCoeff(opt_cond, self.xi[j][t], -x_val[j][t])
                    self.stren.chgCoeff(self.stren.getConstrByName("stren_x" + str(j) + "," + str(t)),
                                        self.rho, 1 - 2 * x_val[j][t])
                    self.stren.chgCoeff(self.stren.getConstrByName("stren_x" + str(j) + "," + str(t)),
                                        self.xi[j][t], 1 - 2 * x_val[j][t])
                    self.stren.getConstrByName("stren_x" + str(j) + "," + str(t)).RHS = -pi_hat[group][j, t]
            for scen in range(group_size):
                self.stren.chgCoeff(opt_cond, self.ell[scen], self.lbs[group*group_size + scen])
                for j in range(self.num_bid_job):
                    self.stren.chgCoeff(opt_cond, self.beta[scen,j], self.win_bid[group*group_size + scen, j])
            self.stren.update()
            self.stren.optimize()
            if self.stren.status == 2:
                coef = {}
                for j in range(self.num_job):
                    for t in range(self.T - self.p[j] + 1):
                        coef[j, t] = pi_hat[group][j, t]+(1-2*x_val[j][t])*self.xi[j][t].X
                pi.append(coef)
            else:
                pi.append(pi_hat[group])
        return pi






    def SolveBen(self, x_input):
        Q_lp = []
        pi = []
        for j in range(self.num_job):
            for t in range(self.T - self.p[j] + 1):
                self.rel.getConstrByName("local_copy"+str(j)+","+str(t)).RHS = x_input[j][t]
        for scen in range(self.num_scen):
            for j in range(self.num_bid_job):
                self.rel.getConstrByName("rel_bid" + str(j)).RHS = self.win_bid[scen, j]
            self.rel.update()
            self.rel.optimize()
            Q_lp.append(self.rel.objVal)
            coef = {}
            for j in range(self.num_job):
                for t in range(self.T - self.p[j] + 1):
                    coef[j, t] = self.rel.getConstrByName("local_copy" + str(j) + "," + str(t)).pi
            pi.append(coef)
        return Q_lp, pi




    def SolveSB(self, pi_hat):
        const = []
        for scen in range(self.num_scen):
            for j in range(self.num_bid_job):
                self.sb.getConstrByName("sb_bid" + str(j)).RHS = self.win_bid[scen, j]
            for j in range(self.num_job):
                for t in range(self.T - self.p[j] + 1):
                    self.sb.getVarByName("sb_x"+str(j)+","+str(t)).obj = -pi_hat[scen][j, t]
            self.sb.update()
            self.sb.optimize()
            const.append(self.sb.objVal)
        return const



    def Warm_Start(self):
        model = self.master.relax()
        model.optimize()
        self.lb = model.objVal
        x_val = {}
        for j in range(self.num_job):
            x_val[j] = [model.getVarByName("x"+str(j)+","+str(t)).X for t in range(self.T - self.p[j] + 1)]
        Q_LP, pi = self.SolveBen(x_val)
        benders = {}
        for j in range(self.num_job):
            for t in range(self.T - self.p[j] + 1):
                benders[j, t] = np.average([pi[s][j, t] for s in range(self.num_scen)])
        self.ub = min(model.objVal-model.getVarByName("theta").X+np.average(Q_LP), self.ub)
        self.master.addLConstr(
            self.theta >= np.average(Q_LP) + gp.quicksum(benders[j, t] * (self.x[j][t] - x_val[j][t]) for j in range(self.num_job)
                                             for t in range(self.T - self.p[j] + 1)))
        self.master.update()




    def LShaped(self):
        print("L-shaped cut:")
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRelax()
        self.CreateSB()
        while self.ub - self.lb >= self.tolerance*abs(self.lb):
            self.Warm_Start()




        def lazy_constraint_callback(model, where):
            if where == GRB.Callback.MIPSOL:
                x_val = {}
                for j in range(self.num_job):
                    x_val[j] = [model.cbGetSolution(self.x[j][t]) for t in range(self.T - self.p[j] + 1)]
                theta_val = model.cbGetSolution(self.theta)
                Q = self.SolveRecourse(x_val)
                Q_hat = np.average(Q)
                if Q_hat - theta_val >= self.tolerance*abs(theta_val):
                    model.cbLazy(self.theta >= Q_hat +
                                           gp.quicksum(
                                               (self.L - Q_hat) * (1 - 2 * x_val[j][t]) * (self.x[j][t] - x_val[j][t])
                                               for j in range(self.num_job) for t in range(self.T - self.p[j] + 1)))


        self.master.Params.Heuristics = 0
        self.master.Params.lazyConstraints = 1
        self.master.Params.TimeLimit = self.time_limit
        self.master.optimize(lazy_constraint_callback)
        self.ub = self.master.objVal
        x_val = {}
        for j in range(self.num_job):
            x_val[j] = [self.x[j][t].X for t in range(self.T - self.p[j] + 1)]
        self.lb = self.master.objBound
        num_nodes_explored = self.master.getAttr(GRB.Attr.NodeCount)
        solution_time = self.master.getAttr(GRB.Attr.Runtime)
        print("upper bound =", self.ub, "lower bound =", self.lb, "running time =", solution_time, "# nodes =",
              num_nodes_explored)
        return self.lb, self.ub, solution_time, num_nodes_explored



    def Benders(self):
        print("Benders cut:")
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRelax()
        while self.ub - self.lb > self.tolerance*abs(self.lb):
            self.Warm_Start()


        def lazy_constraint_callback(model, where):
            if where == GRB.Callback.MIPSOL:
                x_val = {}
                for j in range(self.num_job):
                    x_val[j] = [model.cbGetSolution(self.x[j][t]) for t in range(self.T - self.p[j] + 1)]
                theta_val = model.cbGetSolution(self.theta)
                Q = self.SolveRecourse(x_val)
                Q_hat = np.average(Q)
                if Q_hat - theta_val >= self.tolerance*abs(theta_val):
                    model.cbLazy(self.theta >= Q_hat +
                                           gp.quicksum(
                                               (self.L - Q_hat) * (1 - 2 * x_val[j][t]) * (self.x[j][t] - x_val[j][t])
                                               for j in range(self.num_job) for t in range(self.T - self.p[j] + 1)))
                    Q_LP, pi = self.SolveBen(x_val)
                    benders = {}
                    for j in range(self.num_job):
                        for t in range(self.T - self.p[j] + 1):
                            benders[j, t] = np.average([pi[s][j, t] for s in range(self.num_scen)])
                    model.cbLazy(
                        self.theta >= np.average(Q_LP) + gp.quicksum(
                            benders[j, t] * (self.x[j][t] - x_val[j][t]) for j in range(self.num_job)
                            for t in range(self.T - self.p[j] + 1)))

        self.master.Params.Heuristics = 0
        self.master.Params.lazyConstraints = 1
        self.master.Params.TimeLimit = self.time_limit
        self.master.optimize(lazy_constraint_callback)
        self.ub = self.master.objVal
        x_val = {}
        for j in range(self.num_job):
            x_val[j] = [self.x[j][t].X for t in range(self.T - self.p[j] + 1)]
        self.lb = self.master.objBound
        num_nodes_explored = self.master.getAttr(GRB.Attr.NodeCount)
        solution_time = self.master.getAttr(GRB.Attr.Runtime)
        print("upper bound =", self.ub, "lower bound =", self.lb, "running time =",
              solution_time, "# nodes =",
              num_nodes_explored)
        return self.lb, self.ub, solution_time, num_nodes_explored







    def SB(self):
        print("Strengthened Benders:")
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRelax()
        self.CreateSB()
        while self.ub - self.lb > self.tolerance*abs(self.lb):
            self.Warm_Start()


        def lazy_constraint_callback(model, where):
            if where == GRB.Callback.MIPSOL:
                x_val = {}
                for j in range(self.num_job):
                    x_val[j] = [model.cbGetSolution(self.x[j][t]) for t in range(self.T - self.p[j] + 1)]
                theta_val = model.cbGetSolution(self.theta)
                Q = self.SolveRecourse(x_val)
                Q_hat = np.average(Q)
                if Q_hat - theta_val >= self.tolerance*abs(self.lb):
                    model.cbLazy(self.theta >= Q_hat +
                                           gp.quicksum(
                                               (self.L - Q_hat) * (1 - 2 * x_val[j][t]) * (self.x[j][t] - x_val[j][t])
                                               for j in range(self.num_job) for t in range(self.T - self.p[j] + 1)))
                    Q_LP, pi = self.SolveBen(x_val)
                    const = self.SolveSB(pi)
                    benders = {}
                    for j in range(self.num_job):
                        for t in range(self.T - self.p[j] + 1):
                            benders[j, t] = np.average([pi[s][j, t] for s in range(self.num_scen)])
                    model.cbLazy(
                        self.theta >= np.average(const) + gp.quicksum(
                            benders[j, t] * self.x[j][t] for j in range(self.num_job)
                            for t in range(self.T - self.p[j] + 1)))

        self.master.Params.Heuristics = 0
        self.master.Params.lazyConstraints = 1
        self.master.Params.TimeLimit = self.time_limit
        self.master.optimize(lazy_constraint_callback)
        self.ub = self.master.objVal
        x_val = {}
        for j in range(self.num_job):
            x_val[j] = [self.x[j][t].X for t in range(self.T - self.p[j] + 1)]
        self.lb = self.master.objBound
        num_nodes_explored = self.master.getAttr(GRB.Attr.NodeCount)
        solution_time = self.master.getAttr(GRB.Attr.Runtime)
        print("upper bound =", self.ub, "lower bound =", self.lb, "running time =",
              solution_time, "# nodes =",
              num_nodes_explored)
        return self.lb, self.ub, solution_time, num_nodes_explored



    def Lagrangian(self, num_group):
        print("ReLU Lagrangian cut:")
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRelax()
        self.CreateLag(num_group)
        self.CreateSB()
        while self.ub - self.lb >= self.tolerance*abs(self.lb):
            self.Warm_Start()




        group_size = int(self.num_scen / num_group)
        def lazy_constraint_callback(model, where):
            if where == GRB.Callback.MIPSOL:
                x_val = {}
                for j in range(self.num_job):
                    x_val[j] = [model.cbGetSolution(self.x[j][t]) for t in range(self.T - self.p[j] + 1)]
                theta_val = model.cbGetSolution(self.theta)
                Q = self.SolveRecourse(x_val)
                Q_hat = np.average(Q)
                Q_grouping = [np.average([Q[s] for s in range(group*group_size, (group+1)*group_size)]) for group in range(num_group)]
                if  Q_hat - theta_val >= self.tolerance*abs(theta_val):
                    pi = []
                    for group in range(num_group):
                        coef = {}
                        for j in range(self.num_job):
                            for t in range(self.T - self.p[j] + 1):
                                coef[j, t] = (1 - 2 * x_val[j][t]) * (self.L - Q_grouping[group])
                        pi.append(coef)
                    pi = self.SolveLag(pi, x_val, Q, num_group)
                    lag = {}
                    for j in range(self.num_job):
                        for t in range(self.T - self.p[j] + 1):
                            lag[j, t] = np.average([pi[group][j, t] for group in range(num_group)])
                    model.cbLazy(
                        self.theta >= Q_hat + gp.quicksum(
                            lag[j, t] * (self.x[j][t] - x_val[j][t]) for j in range(self.num_job)
                            for t in range(self.T - self.p[j] + 1)))

        self.master.Params.Heuristics = 0
        self.master.Params.lazyConstraints = 1
        self.master.Params.TimeLimit = self.time_limit
        self.master.optimize(lazy_constraint_callback)
        self.ub = self.master.objVal
        x_val = {}
        for j in range(self.num_job):
            x_val[j] = [self.x[j][t].X for t in range(self.T - self.p[j] + 1)]
        self.lb = self.master.objBound
        num_nodes_explored = self.master.getAttr(GRB.Attr.NodeCount)
        solution_time = self.master.getAttr(GRB.Attr.Runtime)
        print("upper bound =", self.ub, "lower bound =", self.lb, "running time =",
              solution_time, "# nodes =",
              num_nodes_explored)
        return self.lb, self.ub, solution_time, num_nodes_explored







