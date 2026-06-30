#!/usr/bin/env python3
# Re-roda um unico run do KBRL (seed especifico) apos o guard em channel_models.py.
# Importar experiments_kbrl NAO dispara o bloco __main__; herda STEPS=5040 e a classe Evaluator.
import sys
from experiments_kbrl import Evaluator

a_range = [0.97, 0.99]   # KBRL_97
run = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ev = Evaluator(0, a_range)
ev.evaluate(run)
print('run {} CONCLUIDO (guard)'.format(run))
