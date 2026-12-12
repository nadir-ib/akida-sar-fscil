import sys, os, time, threading, builtins, io, glob as G
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp/addendum_energy')
import sampler2, sampler
S = os.path.abspath('fake'); os.makedirs(S, exist_ok=True)
files = {'/sys/class/hwmon/hwmon0/name': 'ina232', '/sys/class/hwmon/hwmon0/power1_input': '9440000',
 '/sys/class/hwmon/hwmon0/curr1_input': '473', '/sys/class/hwmon/hwmon0/in1_input': '20011',
 '/sys/class/hwmon/hwmon0/update_interval': '35', '/sys/class/hwmon/hwmon0/shunt_resistor': '2000',
 '/sys/class/hwmon/hwmon1/name': 'emc2305', '/sys/class/hwmon/hwmon1/fan1_input': '0', '/sys/class/hwmon/hwmon1/fan2_input': '0',
 '/sys/class/hwmon/hwmon1/fan3_input': '0', '/sys/class/hwmon/hwmon1/fan4_input': '0', '/sys/class/hwmon/hwmon1/fan5_input': '0',
 '/sys/class/hwmon/hwmon1/pwm1': '0', '/sys/class/thermal/thermal_zone0/temp': '40000', '/proc/loadavg': '0.10 0.05 0.02 1/703 1'}
F = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]   # true per-core busy
T0 = time.monotonic()
def stat():
    t = time.monotonic() - T0; rows = []
    for i, f in enumerate(F):
        tot = int(100000 * t) + 1000; idle = int(100000 * t * (1 - f) * 0.7) + 500; iow = int(100000 * t * (1 - f) * 0.3) + 100
        busy = tot - idle - iow
        rows.append([busy // 2, 0, busy - busy // 2, idle, iow, 0, 0, 0, 0, 0])
    allc = [sum(r[j] for r in rows) for j in range(10)]
    return 'cpu  ' + ' '.join(map(str, allc)) + '\n' + ''.join(f'cpu{i} ' + ' '.join(map(str, r)) + '\n' for i, r in enumerate(rows)) + 'intr 1 2\nctxt 5\n'
class FakeF(io.StringIO):
    def __init__(s, path): s.path = path; super().__init__(stat() if path == '/proc/stat' else files[path])
    def seek(s, *a):
        r = super().seek(*a); return r
def fopen(path, mode='r', buffering=-1):
    if path.startswith('/sys') or path.startswith('/proc'):
        return FakeF(path)
    return builtins.open(path, mode, buffering=buffering)
def fglob(p):
    import fnmatch
    ks = {k.rsplit('/', 1)[0] if p.endswith('hwmon*') or p.endswith('zone*') else k for k in files}
    return sorted(k for k in ks if fnmatch.fnmatch(k, p))
for mod in (sampler2, sampler):
    mod.open = fopen; mod.glob = type('g', (), {'glob': staticmethod(fglob)})
def run(mod, out):
    stop = out + '.STOP'
    if os.path.exists(stop): os.remove(stop)
    th = threading.Thread(target=mod.main, args=(out, stop)); th.start(); time.sleep(4.3); open(stop, 'w').close(); th.join()
run(sampler2, S + '/p2.txt'); run(sampler, S + '/p1.txt')
print(open(S + '/p2.txt.cores').read())
print('env2', open(S + '/p2.txt.env').read()); print('env1', open(S + '/p1.txt.env').read())
print(open(S + '/p2.txt').readline(), open(S + '/p1.txt').readline())
