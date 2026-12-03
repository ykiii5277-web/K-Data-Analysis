"""Run the built executable with no Python paths or user workspace."""
import os
from pathlib import Path
import subprocess
import sys
import time

exe = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
if out.exists() and any(out.iterdir()):
    raise SystemExit("Use an empty output directory for acceptance.")
out.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
for key in ['VIRTUAL_ENV', 'PYTHONHOME', 'PYTHONPATH']:
    env.pop(key, None)
env['PATH'] = os.environ['WINDIR']+'/System32'
env['QT_QPA_PLATFORM'] = 'offscreen'
env['RESEARCH_AGENT_HOME'] = str(out / 'isolated-data')
log = out / 'isolated-data' / 'startup-error.log'
info = subprocess.STARTUPINFO()
info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
info.wShowWindow = subprocess.SW_HIDE
process = subprocess.Popen([str(exe), '--self-test', str(out)], env=env, cwd=exe.parent, startupinfo=info)
started = time.monotonic()
while process.poll() is None and time.monotonic()-started < 180:
    if log.exists():
        process.kill()
        print(log.read_text(encoding='utf-8'))
        sys.exit(1)
    time.sleep(.3)
if process.poll() is None:
    process.kill()
    process.wait()
    raise RuntimeError('Portable application timed out')
if process.returncode and (out/'selftest-error.log').is_file():
    print((out/'selftest-error.log').read_text(encoding='utf-8'))
assert process.returncode == 0, process.returncode
assert (out/'selftest.json').exists()
print((out/'selftest.json').read_text(encoding='utf-8'))
