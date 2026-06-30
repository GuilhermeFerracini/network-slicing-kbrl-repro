#!/usr/bin/env python3
# Benchmark de escalonamento do KBRL: mede tempo de run() para varios STEPS.
# Uso: OMP_NUM_THREADS=1 python bench_kbrl.py
import time
from numpy.random import default_rng
from scenario_creator import create_env, create_kbrl_agent

SCEN = 0
A_RANGE = [0.97, 0.99]
for steps in [1000, 2000, 4000, 8000]:
    rng = default_rng(seed=0)
    env = create_env(rng, SCEN)
    agent = create_kbrl_agent(rng, SCEN, accuracy_range=A_RANGE)
    t0 = time.time()
    agent.run(env, steps)
    dt = time.time() - t0
    print('STEPS={:>5}  tempo={:7.1f}s  ({:.4f}s/passo)'.format(steps, dt, dt/steps), flush=True)
