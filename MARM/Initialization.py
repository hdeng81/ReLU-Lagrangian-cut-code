import gurobipy as gp
from gurobipy import GRB
import numpy as np
import random
from scipy.stats import beta
import Coef


class MulSIP():
    def __init__(self, instance, T, Nt, num_bi):
        self.f_b = instance.f_b
        self.f_c = instance.f_c
        self.Gamma = instance.Gamma
        self.A = instance.A
        self.R = instance.R
        self.B0 = instance.B0
        self.C0 = instance.C0
        self.m = instance.m
        self.n = instance.n
        self.p = instance.p
        self.g = instance.g
        self.a = instance.a
        self.b = instance.b
        self.d = instance.d
        self.T = T
        self.Nt = Nt
        self.num_bi = num_bi
        self.ub = None


        self.recourse = []
        self.cum_b = []
        self.cum_c = []
        self.theta = []
        for t in range(self.T):
            model = gp.Model("Revenue at stage" + str(t))
            model.params.OutputFlag = 0
            model.Params.NumericFocus = 2
            b = model.addVars(self.m, vtype=GRB.INTEGER)
            c = model.addVars(self.m, vtype=GRB.INTEGER)
            cum_b = {}
            cum_c = {}
            for i in range(self.m):
                for k in range(self.num_bi):
                    cum_b[i, k] = model.addVar(vtype=GRB.BINARY, name="cum_b"+str(t)+str(i)+str(k))
                    cum_c[i, k] = model.addVar(vtype=GRB.BINARY, name="cum_c"+str(t)+str(i)+str(k))
            theta = model.addVar(lb=-GRB.INFINITY, ub=0, name="theta" + str(t))
            for i in range(self.m):
                model.addConstr(gp.quicksum(2**k*cum_b[i,k] for k in range(self.num_bi))-b[i] == 0, name="cum_book_constr_"+str(t)+","+str(i))
                model.addConstr(gp.quicksum(2**k*cum_c[i,k] for k in range(self.num_bi))-c[i] == 0, name="cum_cancel_constr_"+str(t)+","+str(i))
                model.addConstr(b[i] <= 0, name="demand_" + str(t) + "," + str(i))
            model.addConstrs(gp.quicksum(2**k*cum_c[i,k] for k in range(self.num_bi)) -
                             self.Gamma[i]*gp.quicksum(2**k*cum_b[i,k] for k in range(self.num_bi)) <= 0.5 for i in range(self.m))
            model.addConstrs(-gp.quicksum(2 ** k * cum_c[i, k] for k in range(self.num_bi)) +
                             self.Gamma[i] * gp.quicksum(2 ** k * cum_b[i, k] for k in range(self.num_bi)) <= 0.501 for i in
                             range(self.m))
            model.addConstrs(gp.quicksum(self.A[l][i]*gp.quicksum(2**k*(cum_b[i,k]-cum_c[i,k]) for k in range(self.num_bi))
                                         for i in range(self.m))
                                         <= self.R[l] for l in range(self.n))
            model.setObjective(gp.quicksum(self.f_b[i]*b[i] for i in range(self.m)) -
                               gp.quicksum(self.f_c[i]*c[i] for i in range(self.m))+theta, GRB.MAXIMIZE)
            model.update()
            self.recourse.append(model)
            self.cum_b.append(cum_b)
            self.cum_c.append(cum_c)
            self.theta.append(theta)

        for i in range(self.m):
            self.recourse[0].getConstrByName("cum_book_constr_" + str(0) + "," + str(i)).RHS = self.B0[i]
            self.recourse[0].getConstrByName("cum_cancel_constr_" + str(0) + "," + str(i)).RHS = self.C0[i]
            self.recourse[0].getConstrByName("demand_" + str(0) + "," + str(i)).RHS = np.average([self.d[i][0][k] for k in range(Nt)])
        self.recourse[0].update()


        ubs = []
        for t in range(self.T):
            u = []
            for j in range(self.Nt):
                u.append(sum(self.d[i][t][j] * self.f_b[i] for i in range(self.m)))
            ubs.append(max(u))

        self.ub = [sum(ubs)] * self.T
        self.ub.append(0)
        for t in range(self.T - 1, -1, -1):
            self.theta[t].ub = self.ub[t + 1]
            self.recourse[t].update()



    def SolveSub(self, index):
        # input: index[stage t]
        cum_b = []
        cum_c = []
        obj = 0
        self.recourse[0].optimize()
        obj += self.recourse[0].objVal-self.recourse[0].getVarByName("theta" + str(0)).X
        cum_b.append([round(self.cum_b[0][i, k].X) for i in range(self.m) for k in range(self.num_bi)])
        cum_c.append([round(self.cum_c[0][i, k].X) for i in range(self.m) for k in range(self.num_bi)])
        for i in range(self.m):
            self.recourse[1].getConstrByName("cum_book_constr_" + str(1) + "," + str(i)).RHS = \
                sum(2 ** k * cum_b[0][i * self.num_bi + k] for k in range(self.num_bi))
            self.recourse[1].getConstrByName("cum_cancel_constr_" + str(1) + "," + str(i)).RHS = \
                sum(2 ** k * cum_c[0][i * self.num_bi + k] for k in range(self.num_bi))
        for t in range(1, self.T):
            model = self.recourse[t]
            for i in range(self.m):
                model.getConstrByName("demand_"+str(t)+","+str(i)).RHS = self.d[i][t][index[t]]
            model.update()
            model.optimize()
            obj += model.objVal-model.getVarByName("theta" + str(t)).X
            cum_b.append([round(self.cum_b[t][i, k].X) for i in range(self.m) for k in range(self.num_bi)])
            cum_c.append([round(self.cum_c[t][i, k].X) for i in range(self.m) for k in range(self.num_bi)])


            if t >= self.T-1:
                break

            for i in range(self.m):
                self.recourse[t + 1].getConstrByName("cum_book_constr_" + str(t+1) + "," + str(i)).RHS = \
                sum(2**k*cum_b[t][i*self.num_bi+k] for k in range(self.num_bi))
                self.recourse[t + 1].getConstrByName("cum_cancel_constr_" + str(t+1) + "," + str(i)).RHS = \
                sum(2 ** k *cum_c[t][i*self.num_bi+k] for k in range(self.num_bi))
            self.recourse[t+1].update()

        return obj, cum_b, cum_c
















    def SolveRecourse(self, t, j, cum_b_hat, cum_c_hat):
        model = self.recourse[t]
        for i in range(self.m):
            model.getConstrByName("demand_" + str(t) + "," + str(i)).RHS = self.d[i][t][j]
            model.getConstrByName("cum_book_constr_" + str(t) + "," + str(i)).RHS = \
                sum(2 ** k * cum_b_hat[i * self.num_bi + k] for k in range(self.num_bi))
            model.getConstrByName("cum_cancel_constr_" + str(t) + "," + str(i)).RHS = \
                sum(2 ** k * cum_c_hat[i * self.num_bi + k] for k in range(self.num_bi))
        model.update()
        model.optimize()
        return model.objVal











    #================================================================================================
    # =========================================cuts==================================================
    # ===============================================================================================
    # ===============================================================================================




    def BendersCoef(self, t):
        # needs to change the demand before solving the coefficients
        model = self.recourse[t].relax()
        model.optimize()
        Coef_b = [2 ** k * model.getConstrByName("cum_book_constr_" + str(t) + "," + str(i)).pi for i in range(self.m) for
                  k in range(self.num_bi)]
        Coef_c = [2 ** k * model.getConstrByName("cum_cancel_constr_" + str(t) + "," + str(i)).pi for i in range(self.m) for
                  k in range(self.num_bi)]
        return model.objVal, Coef_b, Coef_c







    def InitLag(self):
        self.stren = []
        self.ub[self.T] = 0
        for t in range(self.T - 1):
            model = gp.Model("Strengthening Problem" + str(t))
            model.params.OutputFlag = 0
            model.params.DualReductions = 0
            model.params.Presolve = 0
            xi = {}
            zeta = {}
            mu = {}
            for i in range(self.m):
                for k in range(self.num_bi):
                    # increment for coef_b
                    xi[i, k] = model.addVar(lb=-GRB.INFINITY, ub=0, name="xi" + str(t) + "," + str(i) + "," + str(k))
                    # increment for coef_c
                    zeta[i, k] = model.addVar(lb=-GRB.INFINITY, ub=0, name="zeta" + str(t) + "," + str(i) + "," + str(k))
                mu[i] = model.addVar(name="mu" + str(i))

            alpha = model.addVars(self.m, lb=-GRB.INFINITY)
            beta = model.addVars(self.m, lb=-GRB.INFINITY)
            gamma = model.addVars(self.m)
            eta = model.addVars(self.m)
            lambd = model.addVars(self.n)
            rho = model.addVar(name="rho" + str(t))
            tau = model.addVars(self.m, self.num_bi)
            omega = model.addVars(self.m, self.num_bi)
            phi = model.addVars(self.m, self.num_bi)
            psi = model.addVars(self.m, self.num_bi)
            kappa = model.addVar(lb=0)
            gamma0 = model.addVars(self.m)
            eta0 = model.addVars(self.m)
            lambd0 = model.addVars(self.n)

            model.addLConstr(-(gp.quicksum(0.5 * gamma[i] for i in range(self.m)) +
                               gp.quicksum(0.5 * eta[i] for i in range(self.m)) +
                               gp.quicksum(self.R[l] * lambd[l] for l in range(self.n)) +
                               gp.quicksum(0.5 * gamma0[i] for i in range(self.m)) +
                               gp.quicksum(0.5 * eta0[i] for i in range(self.m)) +
                               gp.quicksum(self.R[l] * lambd0[l] for l in range(self.n)) +
                               gp.quicksum(tau[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               gp.quicksum(omega[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               gp.quicksum(phi[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               gp.quicksum(psi[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               self.ub[t + 2] * kappa)
                             >= 0, name="opt_cond" + str(t))
            for i in range(self.m):
                for k in range(self.num_bi):
                    model.addLConstr(-2 ** k * alpha[i] + tau[i, k] + xi[i, k] + rho +
                                     2 ** k * (- self.Gamma[i] * gamma0[i] + self.Gamma[i] * eta0[i]
                                               + gp.quicksum(self.A[l, i] * lambd0[l] for l in range(self.n)))
                                     >= 0, name="Bt" + str(t) + "," + str(i) + "," + str(k))
                    model.addLConstr(-2 ** k * beta[i] + phi[i, k] + zeta[i, k] + rho +
                                     2 ** k * (gamma0[i] - eta0[i] -
                                               gp.quicksum(self.A[l, i] * lambd0[l] for l in range(self.n)))
                                     >= 0, name="Ct" + str(t) + "," + str(i) + "," + str(k))
                    model.addLConstr(2 ** k * (
                                alpha[i] - self.Gamma[i] * gamma[i] + self.Gamma[i] * eta[i] + gp.quicksum(
                            self.A[l, i] * lambd[l] for l in range(self.n)))
                                     + omega[i, k]
                                     >= 0, name="Bt+1" + str(t) + "," + str(i) + "," + str(k))
                    model.addLConstr(2 ** k * (beta[i] + gamma[i] - eta[i] -
                                               gp.quicksum(self.A[l, i] * lambd[l] for l in range(self.n)))
                                     + psi[i, k]
                                     >= 0, name="Ct+1" + str(t) + "," + str(i) + "," + str(k))
            model.addConstrs(-alpha[i] + mu[i] >= self.f_b[i] for i in range(self.m))
            model.addConstrs(-beta[i] >= -self.f_c[i] for i in range(self.m))
            model.addLConstr(kappa == 1, name="theta_constr" + str(t))
            model.setObjective(gp.quicksum(xi[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               gp.quicksum(zeta[i, k] for i in range(self.m) for k in range(self.num_bi)), GRB.MINIMIZE)
            model.update()
            self.stren.append(model)






    def strenLag(self, t, j, Q, cum_b_hat, cum_c_hat):
        Coef_b = [(1 - 2 * cum_b_hat[self.num_bi * i + k]) * (self.ub[t + 1] - Q) for i in range(self.m) for k in
                  range(self.num_bi)]
        Coef_c = [(1 - 2 * cum_c_hat[self.num_bi * i + k]) * (self.ub[t + 1] - Q) for i in range(self.m) for k in
                  range(self.num_bi)]
        model = self.stren[t]
        opt_cond = model.getConstrByName("opt_cond" + str(t))
        opt_cond.RHS = -Q + np.inner(Coef_b, cum_b_hat) + np.inner(Coef_c, cum_c_hat)
        model.chgCoeff(opt_cond, model.getVarByName("rho" + str(t)), 1 - sum(cum_b_hat) - sum(cum_c_hat))
        for i in range(self.m):
            for k in range(self.num_bi):
                model.getVarByName("xi" + str(t) + "," + str(i) + "," + str(k)).lb = (Q - self.ub[t+1])
                model.getVarByName("zeta" + str(t) + "," + str(i) + "," + str(k)).lb = (Q - self.ub[t+1])
                model.chgCoeff(opt_cond,
                               model.getVarByName("xi" + str(t) + "," + str(i) + "," + str(k)),
                               cum_b_hat[self.num_bi * i + k])
                model.chgCoeff(opt_cond,
                               model.getVarByName("zeta" + str(t) + "," + str(i) + "," + str(k)),
                               cum_c_hat[self.num_bi * i + k])
                Bt_constr = model.getConstrByName("Bt" + str(t) + "," + str(i) + "," + str(k))
                Bt_constr.RHS = -Coef_b[self.num_bi * i + k]
                model.chgCoeff(Bt_constr, model.getVarByName("xi" + str(t) + "," + str(i) + "," + str(k)), 1-2 * cum_b_hat[self.num_bi * i + k])
                model.chgCoeff(Bt_constr, model.getVarByName("rho" + str(t)), 2 * cum_b_hat[self.num_bi * i + k] - 1)
                Ct_constr = model.getConstrByName("Ct" + str(t) + "," + str(i) + "," + str(k))
                Ct_constr.RHS = -Coef_c[self.num_bi * i + k]
                model.chgCoeff(Ct_constr, model.getVarByName("zeta" + str(t) + "," + str(i) + "," + str(k)), 1-2 * cum_c_hat[self.num_bi * i + k])
                model.chgCoeff(Ct_constr, model.getVarByName("rho" + str(t)), 2 * cum_c_hat[self.num_bi * i + k] - 1)
            model.chgCoeff(opt_cond, model.getVarByName("mu" + str(i)), -self.d[i][t + 1][j])
        model.update()
        model.optimize()
        if model.Status == 2:
            stren_b = [model.getVarByName("xi" + str(t) + "," + str(i) + "," + str(k)).X for i in range(self.m) for k in
                       range(self.num_bi)]
            stren_c = [model.getVarByName("zeta" + str(t) + "," + str(i) + "," + str(k)).X for i in range(self.m) for k
                       in range(self.num_bi)]
            C_b = [x + y for x, y in zip(Coef_b, stren_b)]
            C_c = [x + y for x, y in zip(Coef_c, stren_c)]
            return C_b, C_c
        else:
            return Coef_b, Coef_c




    def update(self, t, Q, Coef_b, Coef_c, cum_b_hat, cum_c_hat):
        model = self.stren[t]
        nu = model.addVar(obj=0)
        model.chgCoeff(model.getConstrByName("opt_cond"+str(t)), nu,
                       -Q+np.inner(Coef_b, cum_b_hat)+np.inner(Coef_c, cum_c_hat))
        model.chgCoeff(model.getConstrByName("theta_constr"+str(t)), nu, 1)
        for i in range(self.m):
            for k in range(self.num_bi):
                model.chgCoeff(model.getConstrByName("Bt+1"+str(t)+","+str(i)+","+str(k)), nu, -Coef_b[self.num_bi * i + k])
                model.chgCoeff(model.getConstrByName("Ct+1" + str(t) + "," + str(i) + "," + str(k)), nu,
                               -Coef_c[self.num_bi * i + k])
        model.update()


    def SBupdate(self, t, const, Coef_b, Coef_c):
        model = self.stren[t]
        nu = model.addVar(obj=0)
        model.chgCoeff(model.getConstrByName("opt_cond"+str(t)), nu, -const)
        model.chgCoeff(model.getConstrByName("theta_constr"+str(t)), nu, 1)
        for i in range(self.m):
            for k in range(self.num_bi):
                model.chgCoeff(model.getConstrByName("Bt+1"+str(t)+","+str(i)+","+str(k)), nu, -Coef_b[self.num_bi * i + k])
                model.chgCoeff(model.getConstrByName("Ct+1" + str(t) + "," + str(i) + "," + str(k)), nu,
                               -Coef_c[self.num_bi * i + k])
        model.update()





    def InitIB(self):
        self.stren_ib = []
        self.ub[self.T] = 0
        for t in range(self.T - 1):
            model = gp.Model("Strengthening Problem for Improved Benders" + str(t))
            model.params.OutputFlag = 0
            model.params.DualReductions = 0
            model.params.Presolve = 0
            xi = {}
            zeta = {}
            mu = {}
            for i in range(self.m):
                for k in range(self.num_bi):
                    # increment for coef_b
                    xi[i, k] = model.addVar(lb=-GRB.INFINITY, name="xi_ib" + str(t) + "," + str(i) + "," + str(k))
                    # increment for coef_c
                    zeta[i, k] = model.addVar(lb=-GRB.INFINITY, name="zeta_ib" + str(t) + "," + str(i) + "," + str(k))
                mu[i] = model.addVar(name="mu_ib" + str(i))

            alpha = model.addVars(self.m, lb=-GRB.INFINITY)
            beta = model.addVars(self.m, lb=-GRB.INFINITY)
            gamma = model.addVars(self.m)
            eta = model.addVars(self.m)
            lambd = model.addVars(self.n)
            rho = model.addVar(name="rho_ib" + str(t))
            tau = model.addVars(self.m, self.num_bi)
            omega = model.addVars(self.m, self.num_bi)
            phi = model.addVars(self.m, self.num_bi)
            psi = model.addVars(self.m, self.num_bi)
            kappa = model.addVar(lb=0)
            gamma0 = model.addVars(self.m)
            eta0 = model.addVars(self.m)
            lambd0 = model.addVars(self.n)

            model.addLConstr(-(gp.quicksum(0.5 * gamma[i] for i in range(self.m)) +
                               gp.quicksum(0.5 * eta[i] for i in range(self.m)) +
                               gp.quicksum(self.R[l] * lambd[l] for l in range(self.n)) +
                               gp.quicksum(0.5 * gamma0[i] for i in range(self.m)) +
                               gp.quicksum(0.5 * eta0[i] for i in range(self.m)) +
                               gp.quicksum(self.R[l] * lambd0[l] for l in range(self.n)) +
                               gp.quicksum(tau[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               gp.quicksum(omega[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               gp.quicksum(phi[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               gp.quicksum(psi[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               self.ub[t + 2] * kappa)
                             >= 0, name="opt_cond_ib" + str(t))
            for i in range(self.m):
                for k in range(self.num_bi):
                    model.addLConstr(-2 ** k * alpha[i] + tau[i, k] + xi[i, k] + rho +
                                     2 ** k * (- self.Gamma[i] * gamma0[i] + self.Gamma[i] * eta0[i]
                                               + gp.quicksum(self.A[l, i] * lambd0[l] for l in range(self.n)))
                                     >= 0, name="Bt_ib" + str(t) + "," + str(i) + "," + str(k))
                    model.addLConstr(-2 ** k * beta[i] + phi[i, k] + zeta[i, k] + rho +
                                     2 ** k * (gamma0[i] - eta0[i] -
                                               gp.quicksum(self.A[l, i] * lambd0[l] for l in range(self.n)))
                                     >= 0, name="Ct_ib" + str(t) + "," + str(i) + "," + str(k))
                    model.addLConstr(2 ** k * (
                            alpha[i] - self.Gamma[i] * gamma[i] + self.Gamma[i] * eta[i] + gp.quicksum(
                        self.A[l, i] * lambd[l] for l in range(self.n)))
                                     + omega[i, k]
                                     >= 0, name="Bt+1_ib" + str(t) + "," + str(i) + "," + str(k))
                    model.addLConstr(2 ** k * (beta[i] + gamma[i] - eta[i] -
                                               gp.quicksum(self.A[l, i] * lambd[l] for l in range(self.n)))
                                     + psi[i, k]
                                     >= 0, name="Ct+1_ib" + str(t) + "," + str(i) + "," + str(k))
            model.addConstrs(-alpha[i] + mu[i] >= self.f_b[i] for i in range(self.m))
            model.addConstrs(-beta[i] >= -self.f_c[i] for i in range(self.m))
            model.addLConstr(kappa == 1, name="theta_constr_ib" + str(t))
            model.setObjective(gp.quicksum(xi[i, k] for i in range(self.m) for k in range(self.num_bi)) +
                               gp.quicksum(zeta[i, k] for i in range(self.m) for k in range(self.num_bi)), GRB.MINIMIZE)
            model.update()
            self.stren_ib.append(model)



    def impBen(self, t, j, Q, Coef_b, Coef_c, cum_b_hat, cum_c_hat):
        model = self.stren_ib[t]
        opt_cond = model.getConstrByName("opt_cond_ib"+str(t))
        opt_cond.RHS = -Q + np.inner(Coef_b, cum_b_hat) + np.inner(Coef_c, cum_c_hat)
        model.chgCoeff(opt_cond, model.getVarByName("rho_ib"+str(t)), 1-sum(cum_b_hat)-sum(cum_c_hat))
        for i in range(self.m):
            model.chgCoeff(opt_cond, model.getVarByName("mu_ib" + str(i)), -self.d[i][t + 1][j])
            for k in range(self.num_bi):
                model.chgCoeff(opt_cond,
                               model.getVarByName("xi_ib"+str(t)+","+str(i)+","+str(k)),
                               cum_b_hat[self.num_bi * i + k])
                model.chgCoeff(opt_cond,
                               model.getVarByName("zeta_ib" + str(t) + "," + str(i) + "," + str(k)),
                               cum_c_hat[self.num_bi * i + k])
                Bt_constr = model.getConstrByName("Bt_ib"+str(t)+","+str(i)+","+str(k))
                Bt_constr.RHS = -Coef_b[self.num_bi * i + k]
                model.chgCoeff(Bt_constr, model.getVarByName("xi_ib"+str(t)+","+str(i)+","+str(k)), 1-2 * cum_b_hat[self.num_bi * i + k])
                model.chgCoeff(Bt_constr, model.getVarByName("rho_ib"+str(t)), 2 * cum_b_hat[self.num_bi * i + k]-1)
                Ct_constr = model.getConstrByName("Ct_ib" + str(t) + "," + str(i) + "," + str(k))
                Ct_constr.RHS = -Coef_c[self.num_bi * i + k]
                model.chgCoeff(Ct_constr,  model.getVarByName("zeta_ib" + str(t) + "," + str(i) + "," + str(k)), 1-2 * cum_c_hat[self.num_bi * i + k])
                model.chgCoeff(Ct_constr, model.getVarByName("rho_ib"+str(t)), 2 * cum_c_hat[self.num_bi * i + k] - 1)

        model.update()
        model.optimize()
        if model.Status == 2:
            stren_b = [model.getVarByName("xi_ib"+str(t)+","+str(i)+","+str(k)).X for i in range(self.m) for k in range(self.num_bi)]
            stren_c = [model.getVarByName("zeta_ib"+str(t)+","+str(i)+","+str(k)).X for i in range(self.m) for k in range(self.num_bi)]
            C_b = [z + (1 - 2 * x) * y for x, y, z in zip(cum_b_hat, stren_b, Coef_b)]
            C_c = [z + (1 - 2 * x) * y for x, y, z in zip(cum_c_hat, stren_c, Coef_c)]
            return C_b, C_c
        elif model.Status == 5:
            for i in range(self.m):
                for k in range(self.num_bi):
                    if cum_b_hat[self.num_bi * i + k] == 0 and model.getVarByName(
                            "xi_ib" + str(t) + "," + str(i) + "," + str(k)).UnbdRay <= -1e-3:
                        model.getVarByName("xi_ib" + str(t) + "," + str(i) + "," + str(k)).obj = 0
                    if cum_c_hat[self.num_bi * i + k] == 0 and model.getVarByName(
                            "zeta_ib" + str(t) + "," + str(i) + "," + str(k)).UnbdRay <= -1e-3:
                        model.getVarByName("zeta_ib" + str(t) + "," + str(i) + "," + str(k)).obj = 0
            return Coef_b, Coef_c
        else:
            return Coef_b, Coef_c



    def update_ib(self, t, Q, Coef_b, Coef_c, cum_b_hat, cum_c_hat):
        model = self.stren_ib[t]
        nu = model.addVar(obj=0)
        model.chgCoeff(model.getConstrByName("opt_cond_ib" + str(t)), nu,
                       -Q + np.inner(Coef_b, cum_b_hat) + np.inner(Coef_c, cum_c_hat))
        model.chgCoeff(model.getConstrByName("theta_constr_ib" + str(t)), nu, 1)
        for i in range(self.m):
            for k in range(self.num_bi):
                model.chgCoeff(model.getConstrByName("Bt+1_ib" + str(t) + "," + str(i) + "," + str(k)), nu,
                               -Coef_b[self.num_bi * i + k])
                model.chgCoeff(model.getConstrByName("Ct+1_ib" + str(t) + "," + str(i) + "," + str(k)), nu,
                               -Coef_c[self.num_bi * i + k])
        model.update()



    def SBConst(self, t, C_b, C_c):
        model = self.recourse[t]
        z1 = model.addVars(self.m, self.num_bi, lb=0, ub=1)
        z2 = model.addVars(self.m, self.num_bi, lb=0, ub=1)
        for i in range(self.m):
            for k in range(self.num_bi):
                z1[i, k].obj = -C_b[self.num_bi*i+k]
                z2[i, k].obj = -C_c[self.num_bi*i+k]
                book = model.getConstrByName("cum_book_constr_" + str(t) + "," + str(i))
                model.chgCoeff(book, z1[i, k], -2 ** k)
                book.RHS = 0
                cancel = model.getConstrByName("cum_cancel_constr_" + str(t) + "," + str(i))
                model.chgCoeff(cancel, z2[i, k], -2 ** k)
                cancel.RHS = 0
        model.update()
        model.optimize()
        obj = model.objVal
        model.remove(z1)
        model.remove(z2)
        model.update()
        return obj

    def addSB(self, t, const, C_b, C_c):
        Q = np.average(const)
        Coef_b = [sum(x) / len(x) for x in zip(*C_b)]
        Coef_c = [sum(x) / len(x) for x in zip(*C_c)]
        self.recourse[t].addConstr(self.theta[t] <= Q +
                        gp.quicksum(Coef_b[self.num_bi * i + k] * self.cum_b[t][i, k]
                                    for i in range(self.m) for k in range(self.num_bi)) +
                        gp.quicksum(Coef_c[self.num_bi * i + k] * self.cum_c[t][i, k]
                                    for i in range(self.m) for k in range(self.num_bi)))
        return Q, Coef_b, Coef_c





    def addCut(self, t, Q_hat, Coef_b, Coef_c, cum_b_hat, cum_c_hat):
        Q = np.average(Q_hat)
        C_b = [sum(x) / len(x) for x in zip(*Coef_b)]
        C_c = [sum(x) / len(x) for x in zip(*Coef_c)]
        self.recourse[t].addConstr(self.theta[t] <= Q +
                        gp.quicksum(C_b[self.num_bi * i + k] * (self.cum_b[t][i, k] - cum_b_hat[self.num_bi * i + k])
                                    for i in range(self.m) for k in range(self.num_bi)) +
                        gp.quicksum(C_c[self.num_bi * i + k] * (self.cum_c[t][i, k] - cum_c_hat[self.num_bi * i + k])
                                    for i in range(self.m) for k in range(self.num_bi)))
        self.recourse[t].update()
        return Q, C_b, C_c





    def addLShaped(self, t, Q_hat, cum_b_hat, cum_c_hat):
        model = self.recourse[t]
        Q = np.average(Q_hat)
        Coef_b = [(1 - 2 * cum_b_hat[self.num_bi * i + k]) * (self.ub[t + 1] - Q) for i in range(self.m) for k in
                  range(self.num_bi)]
        Coef_c = [(1 - 2 * cum_c_hat[self.num_bi * i + k]) * (self.ub[t + 1] - Q) for i in range(self.m) for k in
                  range(self.num_bi)]
        # L-shaped cut: theta <= Q + sum_{x\notin I}(UB-Q)(x-0) + sum_{x\in I}(Q-UB)(x-1)
        model.addConstr(self.theta[t] <= Q +
                        gp.quicksum(Coef_b[self.num_bi * i + k] * (self.cum_b[t][i, k] - cum_b_hat[self.num_bi * i + k])
                                    for i in range(self.m) for k in range(self.num_bi)) +
                        gp.quicksum(Coef_c[self.num_bi * i + k] * (self.cum_c[t][i, k] - cum_c_hat[self.num_bi * i + k])
                                    for i in range(self.m) for k in range(self.num_bi)))
        return Q, Coef_b, Coef_c












