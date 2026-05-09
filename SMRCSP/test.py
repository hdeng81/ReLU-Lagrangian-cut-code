import numpy as np
import Coef
import cuts
import csv




tl = 3600
tol = 1e-4



fields = ['J', 'J_b', 'T', '# scen', 'cut', "lb", "ub", "solution time", "# nodes explored"]
rows = []



for A in [5, 7]:
    for B in [5, 10]:
        for C in [10]:
            for D in [10, 100]:


                np.random.seed(1)
                instance = Coef.GenerateInstance(job=A, bid_job=B, T=C, scen=D)

                ip = cuts.TwoStageSIP(instance=instance, time_limit=tl, tolerance=tol)
                lb, ub, solution_time, num_nodes = ip.LShaped()
                rows.append(
                    [A, B, C, D, 'L', lb, ub, solution_time, num_nodes])

                ip = cuts.TwoStageSIP(instance=instance, time_limit=tl, tolerance=tol)
                lb, ub, solution_time, num_nodes = ip.Benders()
                rows.append(
                    [A, B, C, D, 'B', lb, ub, solution_time, num_nodes])

                ip = cuts.TwoStageSIP(instance=instance, time_limit=tl, tolerance=tol)
                lb, ub, solution_time, num_nodes = ip.Lagrangian(int(D/1))
                rows.append(
                    [A, B, C, D, 'R', lb, ub, solution_time, num_nodes])

                ip = cuts.TwoStageSIP(instance=instance, time_limit=tl, tolerance=tol)
                lb, ub, solution_time, num_nodes = ip.SB()
                rows.append(
                    [A, B, C, D, 'SB', lb, ub, solution_time, num_nodes])
              



filename = "SMRCSP.csv"
with open(filename, 'w') as csvfile:
    csvwriter = csv.writer(csvfile)
    csvwriter.writerow(fields)
    csvwriter.writerows(rows)











