"""Follow the locked matrix, publishing completed blocks and running a second frozen route."""
import fcntl
import subprocess
import sys
from pathlib import Path
from time import sleep
from v6_matrix import block

def publish():
    subprocess.run([sys.executable,'v6_report.py'],check=True)

if __name__=='__main__':
    with open('runs/v6_finish.lock','a') as guard,open('runs/v6_matrix.lock','a') as lock:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        published=False
        while True:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not published and (Path('runs/v6load/protocol.json')).exists():
                    publish()
                    published=True
                sleep(30)
        publish()
        if len(list(Path('runs/v6load').glob('*/*.json')))!=1152:
            sys.exit('Incomplete matrix. Resume v6_matrix.py before restarting this script.')
        block('v6margin','margin',138000,16,[(50,50)],3)
        publish()
