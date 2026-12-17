#!/usr/bin/env python3
"""Sample CPU and memory of the mapping node (ROS mapping_node or hound_mapping_dora) from /proc, on the host.

  node_usage_sampler.py OUT_CSV STOP_FILE [PERIOD_S]
Finds the node by the program path in its command line. One row per sample: t, exe, pid, cpu_pct (of one core, from utime+stime),
rss_mb, threads, sys_used_mb (MemTotal - MemAvailable, whole machine). Stops when STOP_FILE contains ALL_DONE.
"""
import os
import sys
import time

out, stop_file = sys.argv[1], sys.argv[2]
period = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
NAMES = ("lib/hound_mapping/mapping_node", "hound_mapping/hound_mapping_dora")
TICK = os.sysconf("SC_CLK_TCK")


def find():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:  # cmdline, not exe: exe of root-owned (container) processes is not readable by a normal user
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                exe = f.read().split(b"\0", 1)[0].decode(errors="replace")
        except OSError:
            continue
        for n in NAMES:
            if exe.endswith(n):
                return int(pid), n.rsplit("/", 1)[1]
    return None, None


def stat(pid):
    with open(f"/proc/{pid}/stat") as f:
        fields = f.read().rsplit(")", 1)[1].split()
    ticks = int(fields[11]) + int(fields[12])  # utime + stime
    rss = thr = 0
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024
            elif line.startswith("Threads:"):
                thr = int(line.split()[1])
    return ticks, rss, thr


def sys_used_mb():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            m[k] = int(v.split()[0])
    return (m["MemTotal"] - m["MemAvailable"]) / 1024


def done():
    try:
        return "ALL_DONE" in open(stop_file).read()
    except OSError:
        return False


with open(out, "w") as f:
    f.write("t,exe,pid,cpu_pct,rss_mb,threads,sys_used_mb\n")
    last = {}
    t0 = time.time()
    while not done():
        pid, name = find()
        if pid:
            try:
                ticks, rss, thr = stat(pid)
                now = time.time()
                if pid in last:
                    lt, lticks = last[pid]
                    cpu = 100.0 * (ticks - lticks) / TICK / (now - lt)
                    f.write(f"{now - t0:.2f},{name},{pid},{cpu:.1f},{rss:.1f},{thr},{sys_used_mb():.0f}\n")
                    f.flush()
                last[pid] = (now, ticks)
            except OSError:
                pass
        time.sleep(period)
