"""V7-E power sampler. Polls the VENTUNO Q board-input INA232 (hwmon 'ina232') every PERIOD s and writes
monotonic_ns, power_uW, curr_mA, bus_mV per line until the stop file appears. Every second it also logs the
hottest thermal zone, the fan speeds, the fan PWM (pwm1), the all-core CPU busy fraction over the last second and the 1-min load average. CLOCK_MONOTONIC is system-wide, so the runner's
event timestamps and these samples share one clock."""
import os, sys, time, glob

PERIOD = 0.010


def find_hwmon(name):
    for h in glob.glob('/sys/class/hwmon/hwmon*'):
        try:
            if open(f'{h}/name').read().strip() == name:
                return h
        except OSError:
            pass
    raise SystemExit(f'no hwmon named {name}')


def main(out, stop):
    h = find_hwmon('ina232'); fan = find_hwmon('emc2305')
    fp, fc, fv = (open(f'{h}/{f}') for f in ('power1_input', 'curr1_input', 'in1_input'))
    zones = [open(z + '/temp') for z in glob.glob('/sys/class/thermal/thermal_zone*')]
    fans = [open(f) for f in sorted(glob.glob(f'{fan}/fan*_input'))]; pwm = open(f'{fan}/pwm1')
    rd = lambda f: (f.seek(0), f.read().strip())[1]
    t_env = 0; cpu0 = None

    def cpu_busy():
        v = [int(x) for x in open('/proc/stat').readline().split()[1:]]
        return sum(v), v[3] + v[4]                       # total jiffies, idle + iowait
    with open(out, 'w', buffering=1 << 16) as o, open(out + '.env', 'w', buffering=1) as e:
        o.write(f'# hwmon {h} update_interval_ms {rd(open(h + "/update_interval"))} shunt_uohm {rd(open(h + "/shunt_resistor"))}\n')
        nxt = time.monotonic()
        while not os.path.exists(stop):
            t = time.monotonic_ns()
            o.write(f'{t} {rd(fp)} {rd(fc)} {rd(fv)}\n')
            if t - t_env > 1_000_000_000:
                t_env = t; temps = []
                for z in zones:
                    try:
                        temps.append(int(rd(z)))
                    except (OSError, ValueError):
                        pass
                tot, idl = cpu_busy(); busy = 1 - (idl - cpu0[1]) / max(tot - cpu0[0], 1) if cpu0 else -1; cpu0 = (tot, idl)
                e.write(f'{t} {max(temps)} {" ".join(rd(f) for f in fans)} {rd(pwm)} {busy:.4f} {open("/proc/loadavg").read().split()[0]}\n')
            nxt += PERIOD; d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.monotonic()


if __name__ == '__main__':
    main(*sys.argv[1:3])
