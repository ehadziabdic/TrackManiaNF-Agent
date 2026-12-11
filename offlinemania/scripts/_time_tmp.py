"""Scratch: measure one episode wall time at a given time_scale, and player PID/leak."""
import argparse
import os
import subprocess
import sys
import time

import gymnasium as gym

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import OfflineMania  # noqa: E402,F401  (registers the gym id)

p = argparse.ArgumentParser()
p.add_argument('--time_scale', type=float, default=20)
p.add_argument('--game_file', default='Game/Windows/OfflineMania.exe')
args = p.parse_args()

t0 = time.time()
env = gym.make('OfflineMania-v0', game_files=args.game_file, no_graphics=True, time_scale=args.time_scale)
t_make = time.time() - t0
ue = env.unwrapped.unity_env
pid = ue._process.pid if ue._process else None
print(f'player pid={pid}  make took {t_make:.2f}s  time_scale={args.time_scale}', flush=True)

t1 = time.time()
state, info = env.reset()
print(f'reset took {time.time()-t1:.2f}s  state shape={getattr(state, "shape", None)} dtype={getattr(state, "dtype", None)} info={info}', flush=True)

t2 = time.time()
total = 0.0
n = 0
while True:
    state, reward, terminated, truncated, info = env.step(env.action_space.sample())
    total += float(reward)
    n += 1
    if n == 1:
        print(f'  first step took {time.time()-t2:.3f}s  reward={reward!r} type={type(reward)} terminated={terminated} truncated={truncated}', flush=True)
    if terminated or truncated:
        break
    if n % 500 == 0:
        print(f'  step {n} at {time.time()-t2:.1f}s running return={total:.2f}', flush=True)
step_time = time.time() - t2
print(f'steps={n} episode step time={step_time:.2f}s ({step_time/n*1000:.1f} ms/step) total return={total:.3f}', flush=True)

t3 = time.time()
env.close()
print(f'close took {time.time()-t3:.2f}s', flush=True)
time.sleep(1.0)
out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout.strip()
print('player still alive after close?', 'YES' if str(pid) in out else 'NO', '|', out.replace('\n', ' ')[:160], flush=True)
print(f'TOTAL WALL {time.time()-t0:.2f}s', flush=True)
