from pathlib import Path
import time,fcntl,sys,subprocess
with open('runs/loop_queue.lock','a') as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not Path('runs/v10dev/effects.csv').exists():
        with open('runs/v10.lock','a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:sys.exit('Restore V10 screening first.')
        time.sleep(15)
    subprocess.run([sys.executable,'v11.py'],check=True)
    subprocess.run([sys.executable,'loop_report.py'],check=True)
