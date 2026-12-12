"""V7 fizibilite: her kontrolu ayri surecte, segfault (negatif donus kodu) halinde 5 kez yeniden dener."""
import subprocess, sys, json, time, os
PY = '/home/umut/DEV/neuromorphic/venv/bin/python'
HERE = os.path.dirname(os.path.abspath(__file__))
def run(args, tries=5):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', TF_USE_LEGACY_KERAS='1', TF_CPP_MIN_LOG_LEVEL='3')
    log = []
    for t in range(1, tries + 1):
        t0 = time.time()
        p = subprocess.run([PY] + args, cwd='/tmp', env=env)
        log.append({'try': t, 'rc': p.returncode, 'wall_s': round(time.time() - t0, 1)})
        if p.returncode == 0: break
        print(f'[retry] {args[0]} rc={p.returncode} (try {t})', flush=True)
    return log
if __name__ == '__main__':
    log = run(sys.argv[1:])
    print('[retry-log]', json.dumps(log), flush=True)
    sys.exit(0 if log[-1]['rc'] == 0 else 1)
