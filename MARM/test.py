import Coef
import SDDiP
import Initialization
import numpy as np
import random
import csv








s = 5
time_limit = 3600


fields = ['cut', "(stat) lower bound", "(best) upper bound",
          "# iter", "running time"]

rows = []




np.random.seed(0)
random.seed(0)


for scen in [3]:
	for t in [4, 6, 8, 10]:
		instance = Coef.AirRev()
		instance.GenerateScenario(total_days=60, num_intervals=t, N0=50, Nt=scen)
		for cut_type in ['B+L', 'B+R', 'SB+L', 'SB+R', 'IB+L', 'IB+R']:
			x = Initialization.MulSIP(instance, T=t, Nt=scen, num_bi=20)
			y = SDDiP.SDDiP(x, sample_size=s, cut_type=cut_type)
			T, Nt, M, lowerbound, upperbound, iter, running_time = y.SolveSDDiP(time_limit=time_limit)
			rows.append([cut_type, lowerbound, upperbound, iter, running_time])



filename = "MARM_1.csv"
with open(filename, 'w') as csvfile:
	csvwriter = csv.writer(csvfile)
	csvwriter.writerow(fields)
	csvwriter.writerows(rows)






fields = ['cut', "(stat) lower bound", "(best) upper bound",
          "# iter", "running time"]

rows = []


np.random.seed(0)
random.seed(0)


for scen in [5]:
	for t in [4, 6, 8, 10]:
		instance = Coef.AirRev()
		instance.GenerateScenario(total_days=60, num_intervals=t, N0=50, Nt=scen)
		for cut_type in ['B+L', 'B+R', 'SB+L', 'SB+R', 'IB+L', 'IB+R']:
			x = Initialization.MulSIP(instance, T=t, Nt=scen, num_bi=20)
			y = SDDiP.SDDiP(x, sample_size=s, cut_type=cut_type)
			T, Nt, M, lowerbound, upperbound, iter, running_time = y.SolveSDDiP(time_limit=time_limit)
			rows.append([cut_type, lowerbound, upperbound, iter, running_time])



filename = "MARM_2.csv"
with open(filename, 'w') as csvfile:
	csvwriter = csv.writer(csvfile)
	csvwriter.writerow(fields)
	csvwriter.writerows(rows)

