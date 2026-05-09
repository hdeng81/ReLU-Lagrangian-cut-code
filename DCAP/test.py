import os
import csv
import Coef
import cuts
import numpy.random as random

filename = "DCAP.csv"
time_limit = 3600
tol = 1e-3

fields = ['m', 'n', 'T', '# scen', 'seed', 'cut', 'lb', 'ub', '#iter', 'solution time']

os.makedirs("instances", exist_ok=True)

file_exists = os.path.exists(filename)
with open(filename, 'a', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)

    if not file_exists:
        csvwriter.writerow(fields)

    for s in [10, 100]:
        for seed in range(5):
            random.seed(seed)
            instance_file = f"instances/DCAP_m2_n2_T4_s{s}_seed{seed}.npz"

            instance = Coef.GenerateInstance(2, 2, 4, s)
            instance.save(instance_file)

            instance = Coef.GenerateInstance.load(instance_file)
            ip = cuts.TwoStageSIP(instance=instance, time_limit=time_limit, tolerance=tol)
            lb, ub, iters, run_time = ip.AugLag()
            csvwriter.writerow([2, 2, 4, s, seed, 'AL', lb, ub, iters, run_time])
            csvfile.flush()
            print(f"Done: m=2, n=2, T=4, s={s}, seed={seed}, cut=AL")

            instance = Coef.GenerateInstance.load(instance_file)
            ip = cuts.TwoStageSIP(instance=instance, time_limit=time_limit, tolerance=tol)
            lb, ub, iters, run_time = ip.Lagrangian()
            csvwriter.writerow([2, 2, 4, s, seed, 'R', lb, ub, iters, run_time])
            csvfile.flush()
            print(f"Done: m=2, n=2, T=4, s={s}, seed={seed}, cut=R")

    for n in [2, 3, 4]:
        for s in [10, 100]:
            for seed in range(5):
                random.seed(seed)
                instance_file = f"instances/DCAP_m{n}_n{n+1}_T{n+2}_s{s}_seed{seed}.npz"

                instance = Coef.GenerateInstance(n, n + 1, n + 2, s)
                instance.save(instance_file)

                instance = Coef.GenerateInstance.load(instance_file)
                ip = cuts.TwoStageSIP(instance=instance, time_limit=time_limit, tolerance=tol)
                lb, ub, iters, run_time = ip.AugLag()
                csvwriter.writerow([n, n + 1, n + 2, s, seed, 'AL', lb, ub, iters, run_time])
                csvfile.flush()
                print(f"Done: m={n}, n={n+1}, T={n+2}, s={s}, seed={seed}, cut=AL")

                instance = Coef.GenerateInstance.load(instance_file)
                ip = cuts.TwoStageSIP(instance=instance, time_limit=time_limit, tolerance=tol)
                lb, ub, iters, run_time = ip.Lagrangian()
                csvwriter.writerow([n, n + 1, n + 2, s, seed, 'R', lb, ub, iters, run_time])
                csvfile.flush()
                print(f"Done: m={n}, n={n+1}, T={n+2}, s={s}, seed={seed}, cut=R")