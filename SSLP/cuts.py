import gurobipy as gp
from gurobipy import GRB
import numpy as np



class TwoStageSIP():
    def __init__(self, instance, time_limit, tolerance):
        self.c = instance.c
        self.q = instance.q
        self.u = instance.u
        self.h = instance.h
        self.ubx = instance.ubx
        self.num_x = len(self.c)
        self.num_y = len(self.q)
        self.num_scen = instance.num_scen
        self.peny = instance.peny
        self.time_limit = time_limit
        self.tolerance = tolerance
        self.ub = GRB.INFINITY
        self.lb = -GRB.INFINITY
        self.L = -self.u * self.num_x



    # master problem
    def CreateMaster(self):
        self.master = gp.Model("Stochastic facility location with random capacities")
        self.master.setParam("OutputFlag", 0)
        self.x = {}
        for j in range(self.num_x):
            self.x[j] = self.master.addVar(vtype=GRB.BINARY, name="x"+str(j))
        self.theta = self.master.addVar(lb=-self.u*self.num_x, name="theta")
        self.master.addLConstr(gp.quicksum(self.x[j] for j in range(self.num_x)) <= self.ubx)
        self.master.setObjective(gp.quicksum(self.c[j] * self.x[j] for j in range(self.num_x)) +
                           self.theta, GRB.MINIMIZE)
        self.master.update()









    def CreateRecourse(self):
        self.rc = gp.Model()
        self.rc.setParam('OutputFlag', 0)
        self.rc.setParam('TimeLimit', 5)
        rc_y = self.rc.addVars(self.num_y, self.num_x, vtype=GRB.BINARY)
        rc_y0 = self.rc.addVars(self.num_x, vtype=GRB.CONTINUOUS)
        for j in range(self.num_x):
            self.rc.addConstr(
                gp.quicksum(self.q[i, j] * rc_y[i, j] for i in range(self.num_y)) - rc_y0[j] <= 0,
                name="rc_constr_" + str(j))
        for i in range(self.num_y):
            self.rc.addConstr(
                gp.quicksum(rc_y[i, j] for j in range(self.num_x)) == 0,
                name="stoc_constr_" + str(i))
        self.rc.setObjective(gp.quicksum(self.peny[j] * rc_y0[j] for j in range(self.num_x)) -
                            gp.quicksum(self.q[i, j] * rc_y[i, j] for i in range(self.num_y) for j in
                                            range(self.num_x)),
                            GRB.MINIMIZE)
        self.rc.update()



    def CreateRelax(self):
        self.rel = gp.Model()
        self.rel.setParam('OutputFlag', 0)
        rel_y = self.rel.addVars(self.num_y, self.num_x)
        rel_y0 = self.rel.addVars(self.num_x)
        rel_x = self.rel.addVars(self.num_x)
        self.rel.addLConstr(gp.quicksum(rel_x) <= self.ubx)
        self.rel.addConstrs(
            gp.quicksum(self.q[i, j] * rel_y[i, j] for i in range(self.num_y)) - rel_y0[j] <= self.u * rel_x[j]
            for j in range(self.num_x))
        for j in range(self.num_x):
            self.rel.addConstr(rel_x[j] == 0, name="local_copy_" + str(j))
        for i in range(self.num_y):
            self.rel.addConstr(
                gp.quicksum(rel_y[i, j] for j in range(self.num_x)) == 0,
                name="rel_stoc_constr_" + str(i))

        self.rel.setObjective(gp.quicksum(self.peny[j] * rel_y0[j] for j in range(self.num_x)) -
                            gp.quicksum(self.q[i, j] * rel_y[i, j] for i in range(self.num_y) for j in
                                            range(self.num_x)),
                            GRB.MINIMIZE)
        self.rel.update()



    def CreateSB(self):
        self.sb = gp.Model()
        self.sb.setParam('OutputFlag', 0)
        self.sb.setParam('TimeLimit', 5)
        sb_y = self.sb.addVars(self.num_y, self.num_x, vtype=GRB.BINARY)
        sb_y0 = self.sb.addVars(self.num_x, vtype=GRB.CONTINUOUS)
        sb_x = {}
        for j in range(self.num_x):
            sb_x[j] = self.sb.addVar(lb=0, ub=1, name="sb_x"+str(j))
        self.sb.addLConstr(gp.quicksum(sb_x[j] for j in range(self.num_x)) <= self.ubx)
        for j in range(self.num_x):
            self.sb.addConstr(
                gp.quicksum(self.q[i, j] * sb_y[i, j] for i in range(self.num_y)) - sb_y0[j] <= self.u * sb_x[j])
        for i in range(self.num_y):
            self.sb.addConstr(
                gp.quicksum(sb_y[i, j] for j in range(self.num_x)) == 0,
                name="sb_stoc_constr_" + str(i))
        self.sb.setObjective(gp.quicksum(self.peny[j] * sb_y0[j] for j in range(self.num_x)) -
                            gp.quicksum(self.q[i, j] * sb_y[i, j] for i in range(self.num_y) for j in
                                            range(self.num_x)),
                            GRB.MINIMIZE)
        self.sb.update()











    def CreateLag(self, num_group):
        group_size = int(self.num_scen / num_group)
        self.stren = gp.Model()
        self.stren.Params.OutputFlag = 0
        self.xi = self.stren.addVars(self.num_x, lb=0)
        alpha = self.stren.addVars(group_size, self.num_x)
        self.beta = self.stren.addVars(group_size, self.num_y, lb=-GRB.INFINITY)
        self.phi = self.stren.addVar(vtype=GRB.CONTINUOUS, lb=0)
        gamma = self.stren.addVars(self.num_x, lb=-GRB.INFINITY, ub=0)
        eta = self.stren.addVars(group_size, self.num_y, self.num_x, lb=-GRB.INFINITY, ub=0)
        self.ell = self.stren.addVars(group_size, lb=0)
        omega = self.stren.addVar(lb=-GRB.INFINITY, ub=0)

        self.stren.setObjective(gp.quicksum(self.xi), GRB.MAXIMIZE)
        self.stren.addConstr(gp.quicksum(gamma) + gp.quicksum(eta) + omega*self.ubx >= 0, name="constr1")
        for j in range(self.num_x):
            self.stren.addConstr(omega + gp.quicksum(self.u * alpha[scen, j] for scen in range(group_size)) + gamma[j]
                                 <= 0, name="constr2" + str(j))
        self.stren.addConstrs(-self.q[i, j] * self.ell[scen]
                              - self.q[i, j] * alpha[scen, j] + self.beta[scen, i] + eta[scen, i, j] <= -self.q[i, j]/group_size
                              for i in range(self.num_y) for j in range(self.num_x) for scen in range(group_size))
        self.stren.addConstrs(self.peny[j] * self.ell[scen] + alpha[scen, j] <= self.peny[j]/group_size for j in range(self.num_x)
                              for scen in range(group_size))
        self.stren.update()

        sub = gp.Model()
        sub.Params.OutputFlag = 0
        y = sub.addVars(self.num_y, self.num_x)
        y0 = sub.addVars(self.num_x)
        x = sub.addVars(self.num_x)
        sub.addConstr(gp.quicksum(x) <= self.ubx)
        sub.addConstrs(
            gp.quicksum(self.q[i, j] * y[i, j] for i in range(self.num_y)) - y0[j] <= self.u * x[j]
            for j in range(self.num_x))
        for i in range(self.num_y):
            sub.addConstr(
                gp.quicksum(y[i, j] for j in range(self.num_x)) == 0,
                name="stoc_constr_" + str(i))

        sub.setObjective(gp.quicksum(self.peny[j] * y0[j] for j in range(self.num_x)) -
                         gp.quicksum(self.q[i, j] * y[i, j] for i in range(self.num_y) for j in
                                     range(self.num_x)),
                         GRB.MINIMIZE)
        sub.update()
        self.lbs = []
        for s in range(self.num_scen):
            for i in range(self.num_y):
                sub.getConstrByName("stoc_constr_" + str(i)).RHS = self.h[s][i]
            sub.update()
            sub.optimize()
            self.lbs.append(sub.objVal)





    def SolveRecourse(self, x_input):
        rcQ = []
        for j in range(self.num_x):
            self.rc.getConstrByName("rc_constr_" + str(j)).RHS = self.u * x_input[j]
        for s in range(self.num_scen):
            for i in range(self.num_y):
                self.rc.getConstrByName("stoc_constr_" + str(i)).RHS = self.h[s][i]
            self.rc.update()
            self.rc.optimize()
            rcQ.append(self.rc.ObjBound)
        return rcQ









    def SolveLag(self, pi_hat, x_val, Q_val, num_group):
        group_size = int(self.num_scen / num_group)
        pi = []
        for group in range(num_group):
            self.stren.chgCoeff(self.stren.getConstrByName("constr1"), self.phi, 1 - sum(x_val))
            self.stren.getConstrByName("constr1").RHS = Q_val[group] - sum(
                pi_hat[group][j] * x_val[j] for j in range(self.num_x))
            for j in range(self.num_x):
                self.stren.chgCoeff(self.stren.getConstrByName("constr1"), self.xi[j], -x_val[j])
                self.stren.chgCoeff(self.stren.getConstrByName("constr2" + str(j)), self.xi[j],
                                    1 - 2 * x_val[j])
                self.stren.chgCoeff(self.stren.getConstrByName("constr2" + str(j)), self.phi,
                                    1 - 2 * x_val[j])
                self.stren.getConstrByName("constr2" + str(j)).RHS = -pi_hat[group][j]

            for scen in range(group_size):
                self.stren.chgCoeff(self.stren.getConstrByName("constr1"), self.ell[scen],
                                    self.lbs[group * group_size + scen])
                for i in range(self.num_y):
                    self.stren.chgCoeff(self.stren.getConstrByName("constr1"), self.beta[scen, i],
                                        self.h[group * group_size + scen][i])
            self.stren.update()
            self.stren.optimize()
            if self.stren.status == 2:
                pi.append([pi_hat[group][j] + (1 - 2 * x_val[j]) * self.xi[j].X for j in range(self.num_x)])
            else:
                pi.append(pi_hat[group])
        return pi






    def SolveBen(self, x_input):
        Q_lp = []
        pi = []
        for j in range(self.num_x):
            self.rel.getConstrByName("local_copy_" + str(j)).RHS = x_input[j]
        for s in range(self.num_scen):
            for i in range(self.num_y):
                self.rel.getConstrByName("rel_stoc_constr_" + str(i)).RHS = self.h[s][i]
            self.rel.update()
            self.rel.optimize()
            Q_lp.append(self.rel.ObjBound)
            pi.append([self.rel.getConstrByName("local_copy_" + str(j)).pi for j in range(self.num_x)])
        return np.average(Q_lp), pi



    def SolveSB(self, pi_hat):
        const = []
        for s in range(self.num_scen):
            for j in range(self.num_x):
                self.sb.getVarByName("sb_x"+str(j)).obj = -pi_hat[s][j]
            for i in range(self.num_y):
                self.sb.getConstrByName("sb_stoc_constr_" + str(i)).RHS = self.h[s][i]
            self.sb.update()
            self.sb.optimize()
            const.append(self.sb.objVal)
        return const






    def Warm_Start(self):
        model = self.master.relax()
        model.optimize()
        self.lb = model.objVal
        x_val = [model.getVarByName("x"+str(j)).X for j in range(self.num_x)]
        Q_LP, pi = self.SolveBen(x_val)
        benders = [sum(x) / len(x) for x in zip(*pi)]
        self.master.addLConstr(
            self.theta >= Q_LP + gp.quicksum(benders[j] * (self.x[j] - x_val[j]) for j in range(self.num_x)))
        self.ub = min(sum(self.c[j] * x_val[j] for j in range(self.num_x)) + Q_LP, self.ub)
        self.master.update()





    # ===========================================================================================
    # ============================ Branch and cut ===============================================
    # ===========================================================================================





    def LShaped(self):
        print("L-shaped cut:")
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRelax()
        while self.ub - self.lb >= self.tolerance*abs(self.lb):
            self.Warm_Start()



        def lazy_constraint_callback(model, where):
            if where == GRB.Callback.MIPSOL:
                x_val = [model.cbGetSolution(self.x[j]) for j in range(self.num_x)]
                theta_val = model.cbGetSolution(self.theta)
                Q = self.SolveRecourse(x_val)
                Q_hat = np.average(Q)
                if Q_hat - theta_val >= self.tolerance*abs(theta_val):
                    model.cbLazy(self.theta >= Q_hat +
                                           gp.quicksum(
                                               (self.L - Q_hat) * (1 - 2 * x_val[j]) * (self.x[j] - x_val[j])
                                               for j in range(self.num_x)))

        self.master.Params.Heuristics = 0
        self.master.Params.lazyConstraints = 1
        self.master.Params.TimeLimit = self.time_limit
        self.master.optimize(lazy_constraint_callback)
        self.ub = self.master.objVal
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
        while self.ub - self.lb >= self.tolerance*abs(self.lb):
            self.Warm_Start()

        def lazy_constraint_callback(model, where):
            if where == GRB.Callback.MIPSOL:
                x_val = [model.cbGetSolution(self.x[j]) for j in range(self.num_x)]
                theta_val = model.cbGetSolution(self.theta)
                Q = self.SolveRecourse(x_val)
                Q_hat = np.average(Q)
                if Q_hat - theta_val >= self.tolerance*abs(theta_val):
                    Q_LP, pi = self.SolveBen(x_val)
                    benders = [sum(x) / len(x) for x in zip(*pi)]
                    model.cbLazy(self.theta >= Q_hat +
                                 gp.quicksum(
                                     (self.L - Q_hat) * (1 - 2 * x_val[j]) * (self.x[j] - x_val[j])
                                     for j in range(self.num_x)))
                    model.cbLazy(self.theta >= Q_LP + gp.quicksum(benders[j] * (self.x[j] - x_val[j]) for j in range(self.num_x)))

        self.master.Params.Heuristics = 0
        self.master.Params.lazyConstraints = 1
        self.master.Params.TimeLimit = self.time_limit
        self.master.optimize(lazy_constraint_callback)
        self.ub = self.master.objVal
        self.lb = self.master.objBound
        num_nodes_explored = self.master.getAttr(GRB.Attr.NodeCount)
        solution_time = self.master.getAttr(GRB.Attr.Runtime)
        print("upper bound =", self.ub, "lower bound =", self.lb, "running time =", solution_time, "# nodes =",
              num_nodes_explored)
        return self.lb, self.ub, solution_time, num_nodes_explored










  




    def Lagrangian(self, num_group):
        print("ReLU Lagrangian cut:")
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRelax()
        self.CreateLag(num_group)
        while self.ub - self.lb >= self.tolerance*abs(self.lb):
            self.Warm_Start()

        group_size = int(self.num_scen / num_group)
        def lazy_constraint_callback(model, where):
            if where == GRB.Callback.MIPSOL:
                x_val = [model.cbGetSolution(self.x[j]) for j in range(self.num_x)]
                theta_val = model.cbGetSolution(self.theta)
                Q = self.SolveRecourse(x_val)
                Q_hat = np.average(Q)
                Q_grouping = [np.average([Q[s] for s in range(group * group_size, (group + 1) * group_size)]) for group
                              in range(num_group)]
                if Q_hat - theta_val >= self.tolerance*abs(theta_val):
                    pi = []
                    for group in range(num_group):
                        pi.append([(1 - 2 * x_val[j]) * (self.L - Q_grouping[group]) for j in range(self.num_x)])
                    pi = self.SolveLag(pi, x_val, Q_grouping, num_group)
                    lag = [sum(x) / len(x) for x in zip(*pi)]
                    model.cbLazy(self.theta >= Q_hat + gp.quicksum(lag[j] * (self.x[j] - x_val[j])
                        for j in range(self.num_x)))

        self.master.Params.Heuristics = 0
        self.master.Params.lazyConstraints = 1
        self.master.Params.TimeLimit = self.time_limit
        self.master.optimize(lazy_constraint_callback)
        self.ub = self.master.objVal
        self.lb = self.master.objBound
        num_nodes_explored = self.master.getAttr(GRB.Attr.NodeCount)
        solution_time = self.master.getAttr(GRB.Attr.Runtime)
        print("upper bound =", self.ub, "lower bound =", self.lb, "running time =", solution_time, "# nodes =",
              num_nodes_explored)
        return self.lb, self.ub, solution_time, num_nodes_explored











    def SB(self):
        print("Strengthened Benders:")
        self.CreateMaster()
        self.CreateRecourse()
        self.CreateRelax()
        self.CreateSB()
        while self.ub - self.lb >= self.tolerance*abs(self.lb):
            self.Warm_Start()

        def lazy_constraint_callback(model, where):
            if where == GRB.Callback.MIPSOL:
                x_val = [model.cbGetSolution(self.x[j]) for j in range(self.num_x)]
                theta_val = model.cbGetSolution(self.theta)
                Q = self.SolveRecourse(x_val)
                Q_hat = np.average(Q)
                if Q_hat - theta_val >= self.tolerance*abs(theta_val):
                    model.cbLazy(self.theta >= Q_hat + gp.quicksum((self.L - Q_hat) * (1 - 2 * x_val[j]) * (self.x[j] - x_val[j]) for j in
                range(self.num_x)))
                    Q_LP, pi = self.SolveBen(x_val)
                    const = self.SolveSB(pi)
                    benders = [sum(x) / len(x) for x in zip(*pi)]
                    model.cbLazy(self.theta >= np.average(const) + gp.quicksum(benders[j] * self.x[j] for j in range(self.num_x)))

        self.master.Params.Heuristics = 0
        self.master.Params.lazyConstraints = 1
        self.master.Params.TimeLimit = self.time_limit
        self.master.optimize(lazy_constraint_callback)
        self.ub = self.master.objVal
        self.lb = self.master.objBound
        num_nodes_explored = self.master.getAttr(GRB.Attr.NodeCount)
        solution_time = self.master.getAttr(GRB.Attr.Runtime)
        print("upper bound =", self.ub, "lower bound =", self.lb, "running time =", solution_time, "# nodes =",
              num_nodes_explored)
        return self.lb, self.ub, solution_time, num_nodes_explored












