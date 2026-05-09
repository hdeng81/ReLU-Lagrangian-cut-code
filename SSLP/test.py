import os
import csv
import Coef
import cuts
import numpy.random as random

filename = "SSLP.csv"
time_limit = 3600
tol = 1e-4

fields = ['m', 'n', '# scen', 'seed', 'cut', 'lb', 'ub', 'solution time', '# nodes explored']

file_exists = os.path.exists(filename)
with open(filename, 'a', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)

    if not file_exists:
        csvwriter.writerow(fields)

    for n in [20, 30]:
        for s in [10, 50, 100, 200]:
            for seed in range(5):
                random.seed(seed)
                instance_file = f"instances/SSLP_n{n}_s{s}_seed{seed}.npz"

                instance = Coef.GenerateInstance(n, n, s)
                instance.save(instance_file)

                instance = Coef.GenerateInstance.load(instance_file)
                ip = cuts.TwoStageSIP(instance=instance, time_limit=time_limit, tolerance=tol)
                lb, ub, solution_time, num_nodes = ip.LShaped()
                csvwriter.writerow([n, n, s, seed, 'L', lb, ub, solution_time, num_nodes])
                csvfile.flush()
                print(f"Done: n={n}, s={s}, seed={seed}, cut=L")

                instance = Coef.GenerateInstance.load(instance_file)
                ip = cuts.TwoStageSIP(instance=instance, time_limit=time_limit, tolerance=tol)
                lb, ub, solution_time, num_nodes = ip.Benders()
                csvwriter.writerow([n, n, s, seed, 'B', lb, ub, solution_time, num_nodes])
                csvfile.flush()
                print(f"Done: n={n}, s={s}, seed={seed}, cut=B")

                instance = Coef.GenerateInstance.load(instance_file)
                ip = cuts.TwoStageSIP(instance=instance, time_limit=time_limit, tolerance=tol)
                lb, ub, solution_time, num_nodes = ip.Lagrangian(s)
                csvwriter.writerow([n, n, s, seed, 'R', lb, ub, solution_time, num_nodes])
                csvfile.flush()
                print(f"Done: n={n}, s={s}, seed={seed}, cut=R")

                instance = Coef.GenerateInstance.load(instance_file)
                ip = cuts.TwoStageSIP(instance=instance, time_limit=time_limit, tolerance=tol)
                lb, ub, solution_time, num_nodes = ip.SB()
                csvwriter.writerow([n, n, s, seed, 'SB', lb, ub, solution_time, num_nodes])
                csvfile.flush()
                print(f"Done: n={n}, s={s}, seed={seed}, cut=SB")