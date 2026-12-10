"""Run the real smoke, kill after durable commit, restart identically and verify.

Run only on a fresh checkpoint, from the project root, with MPS access.
"""
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
checkpoint = ROOT / 'checkpoints/pointwise.sqlite'
if checkpoint.exists():
    db = sqlite3.connect(checkpoint)
    assert db.execute('SELECT count(*) FROM scores').fetchone()[0] == 0, 'Use existing recovery evidence; do not destroy scores'
    db.close()
command = [sys.executable, '-u', 'run.py', '--phase', 'smoke']
logs = ROOT / 'work/logs'
logs.mkdir(parents=True, exist_ok=True)
log = logs / 'smoke_interrupted.log'
with log.open('w') as stream:
    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
    while process.poll() is None:
        if 'COMMIT batch=' in log.read_text():
            process.kill()
            process.wait()
            break
        time.sleep(0.1)
assert process.returncode == -signal.SIGKILL, log.read_text()[-3000:]
db = sqlite3.connect(checkpoint)
saved = db.execute('SELECT count(*) FROM scores').fetchone()[0]
assert saved > 0
record = dict(command=command, exit_code=process.returncode, saved_after_hard_kill=saved,
              integrity=db.execute('PRAGMA integrity_check').fetchone()[0])
db.close()
(ROOT / 'work/smoke_interruption.json').write_text(json.dumps(record, indent=2) + '\n')
with (logs / 'smoke_resumed.log').open('w') as stream:
    subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
subprocess.run([sys.executable, 'verify.py', 'recovery'], check=True)
