#!/bin/bash
cd "$(dirname "$0")"
PY=../../env/venv/bin/python
SUP="$PY supervisor.py --cap 8 --stall 600 --tries 3"
$SUP --log ../logs/quality.log   -- $PY agents.py quality   || echo "[final] quality FAILED"
$SUP --log ../logs/grounding.log -- $PY agents.py grounding || echo "[final] grounding FAILED"
$PY agents.py weights
for v in full noq noc none; do
  $SUP --log ../logs/train_$v.log -- $PY train_agent.py --variant $v --steps 100 || echo "[final] train $v FAILED"
done
$SUP --log ../logs/eval.log -- $PY eval_all.py --methods agent_full agent_noq agent_noc agent_none || echo "[final] eval FAILED"
echo "[final] FINAL-CHAIN-DONE $(date +%H:%M:%S)"
