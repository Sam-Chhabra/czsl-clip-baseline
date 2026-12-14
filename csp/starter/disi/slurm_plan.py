#!/usr/bin/env python3
"""Work out where and how this user's jobs can run on the DISI Slurm cluster.

Reads the account, its parent account and QoS (sacctmgr) and the partitions' rules
(scontrol), then finds a request that Slurm accepts by submitting tiny real jobs
(`hostname`, cancelled at once if accepted). On this cluster sbatch --test-only gives
"Unspecified error" for everything, and the site's submit filter may want the request
written in a particular way (explicit account, QoS, -N/-n, --mem-per-cpu, typed GPU),
so several ways of writing it are tried, the most likely first, within a fixed budget.

Diagnostics go to stderr; the plan goes to stdout, one line per job:

    <job> <complete sbatch resource options>

Standard library only (runs with the cluster's default python3).
"""
import os
import re
import subprocess
import sys

ME = os.environ.get("USER") or subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip()
ATTEMPTS = "logs/submit_attempts.txt"
BUDGET = 110                                        # max probe submissions in total
EXCLUDE = {"admin", "innova", "ice4hpc"}           # staff, a project, the JupyterHub service
PREFER = ["edu-thesis", "edu-long", "long", "edu-medium", "medium", "edu-short", "short"]
GPU_FORMS = ["gpu:1", "gpu:l40s:1", "gpu:a30.24:1"]

# job: (gpu?, wanted time, minimum time, memory candidates, cpus). GPU jobs are planned first:
# they find the accepted request style, which the CPU jobs then reuse.
JOBS = [
    ("gputest", True, "00:10:00", "00:05:00", ["16G", "8G"], 2),
    ("ut-zappos", True, "04:00:00", "1:00:00", ["32G", "24G", "16G"], 8),
    ("mit-states", True, "10:00:00", "2:00:00", ["64G", "48G", "32G"], 8),
    ("cgqa-closed", True, "08:00:00", "2:00:00", ["64G", "48G", "32G"], 8),
    ("cgqa-open", True, "23:00:00", "6:00:00", ["240G", "200G", "160G", "128G", "96G", "64G"], 8),
    ("setup", False, "10:00:00", "2:00:00", ["16G"], 4),
    ("report", False, "00:30:00", "00:10:00", ["8G"], 2),
]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return r.returncode, (r.stdout or ""), (r.stderr or "")
    except Exception as e:  # command missing, timeout
        return 1, "", str(e)


def secs(t):
    t = (t or "").strip()
    if not t or t.upper() in ("UNLIMITED", "INFINITE", "NONE", "N/A"):
        return 10 ** 9
    d = 0
    if "-" in t:
        d, t = t.split("-", 1)
        d = int(d)
    p = [int(x) for x in t.split(":")]
    h, m, s = (0, p[0], 0) if len(p) == 1 else (0, p[0], p[1]) if len(p) == 2 else (p[0], p[1], p[2])
    return d * 86400 + h * 3600 + m * 60 + s


def fmt(sec):
    d, r = divmod(int(sec), 86400)
    h, r = divmod(r, 3600)
    m, s = divmod(r, 60)
    return (f"{d}-" if d else "") + f"{h:02d}:{m:02d}:{s:02d}"


def mb(x):
    m = re.match(r"([\d.]+)\s*([KMGT]?)", str(x).strip().upper())
    if not m:
        return None
    return int(float(m.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}[m.group(2) or "M"])


def tres(s, key):
    m = re.search(rf"(?:^|,){re.escape(key)}=([^,]+)", s or "")
    return m.group(1) if m else None


# --- account, parent account and QoS ---
_, out, _ = run(["sacctmgr", "-nP", "show", "user", ME, "format=defaultaccount"])
ACC = out.strip().splitlines()[0].strip() if out.strip() else ""
_, out, _ = run(["sacctmgr", "-nP", "show", "assoc", f"user={ME}", "format=account,partition,qos,defaultqos"])
assocs = [line.split("|") for line in out.strip().splitlines() if line.strip()]
acc_parts = {a[1] for a in assocs if len(a) > 1 and a[1]}
qos_names = sorted({q for a in assocs if len(a) > 2 for q in a[2].split(",") if q})
PARENT = ""
if ACC:
    _, out, _ = run(["sacctmgr", "-nP", "show", "assoc", f"account={ACC}", "format=account,parentname"])
    parents = [line.split("|")[1] for line in out.strip().splitlines() if "|" in line and line.split("|")[1]]
    PARENT = parents[0] if parents else ""
log(f"account: {ACC or '(none)'} (parent {PARENT or '?'})   QoS: {','.join(qos_names) or '(default)'}   "
    f"association partitions: {','.join(sorted(acc_parts)) or 'any'}")

qos = {}
if qos_names:
    _, out, _ = run(["sacctmgr", "-nP", "show", "qos", ",".join(qos_names),
                     "format=name,maxwall,maxtres,maxtrespu,flags"])
    for line in out.strip().splitlines():
        f = line.split("|")
        if len(f) >= 4:
            qos[f[0]] = {"maxwall": f[1], "maxtres": f[2], "maxtrespu": f[3]}
            log(f"qos {f[0]}: maxwall={f[1] or '-'} maxtres={f[2] or '-'} maxtres/user={f[3] or '-'}")

# --- what the queue shows: is anyone submitting right now, and with which account/QoS ---
_, out, _ = run(["squeue", "-a", "-h", "-o", "%V|%u|%a|%q|%P|%T"])
rows = [r.split("|") for r in out.strip().splitlines() if r.count("|") == 5]
if rows:
    newest = max(r[0] for r in rows)
    others = [r for r in rows if r[1] != ME]
    log(f"queue: {len(rows)} jobs ({len(others)} from other users), newest submitted {newest}")
    combos = {}
    for r in others:
        if r[4].startswith("edu"):
            k = f"account={r[2]} qos={r[3]} partition={r[4]}"
            combos[k] = combos.get(k, 0) + 1
    for k, n in sorted(combos.items(), key=lambda x: -x[1])[:6]:
        log(f"  others on edu partitions: {n} x {k}")
else:
    log("queue: no jobs visible")

# --- partitions ---
_, out, _ = run(["scontrol", "-a", "-o", "show", "partition"])
parts = {}
for line in out.strip().splitlines():
    kv = dict(re.findall(r"(\w+)=(\S*)", line))
    if "PartitionName" in kv:
        parts[kv["PartitionName"]] = kv
_, out, _ = run(["sinfo", "-a", "-h", "-o", "%R %m"])
node_mem = {}
for line in out.strip().splitlines():
    f = line.split()
    if len(f) == 2 and mb(f[1].rstrip("+")):
        node_mem[f[0]] = min(node_mem.get(f[0], 10 ** 12), mb(f[1].rstrip("+")))


def usable(p):
    if p in EXCLUDE or parts[p].get("State", "UP") != "UP":
        return False
    return not acc_parts or p in acc_parts


def listed(p):
    """the account, or its parent account, is named in AllowAccounts"""
    allow = parts[p].get("AllowAccounts", "ALL").split(",")
    return "ALL" in allow or (ACC and ACC in allow) or (PARENT and PARENT in allow)


cands = [p for p in parts if usable(p)]
cands.sort(key=lambda p: (0 if listed(p) else 1, PREFER.index(p) if p in PREFER else len(PREFER),
                          -secs(parts[p].get("MaxTime"))))
log("partitions to try: " + (", ".join(
    f"{p} (accounts {parts[p].get('AllowAccounts', 'ALL')}, max {parts[p].get('MaxTime')}"
    f"{', yours via ' + PARENT if PARENT and PARENT in parts[p].get('AllowAccounts', '').split(',') else ''})"
    for p in cands) or "none"))

# --- request styles, most likely first ---
A = ["-A", ACC] if ACC else []
Q = [f"--qos={qos_names[0]}"] if qos_names else []
NN = ["-N", "1", "-n", "1"]
STYLES = []
for base, memflag in [
    (A + Q + NN, "mem-per-cpu"),    # the wiki's own style, everything explicit
    (A + Q, "mem"),
    (A + NN, "mem-per-cpu"),
    (A, "mem"),
    (Q + NN, "mem-per-cpu"),
    (Q, "mem"),
    (NN, "mem-per-cpu"),
    ([], "mem"),
    (A + ["--qos=gpuedu"] + NN, "mem-per-cpu"),
    (A + ["--qos=gpuedu"], "mem"),
]:
    st = {"base": base, "memflag": memflag}
    if st not in STYLES:
        STYLES.append(st)

DEEP = STYLES + [dict(STYLES[0], script=True), dict(STYLES[1], script=True)]

attempts = 0
probe_cache = {}
good = None   # (style, gpu form) that Slurm accepted


def submit_probe(p, style, gres):
    global attempts
    attempts += 1
    t = fmt(min(300, secs(parts[p].get("MaxTime"))))
    mem = ["--mem-per-cpu=2G"] if style["memflag"] == "mem-per-cpu" else ["--mem=2G"]
    if style.get("script"):
        with open("logs/czsl_probe.sh", "w") as f:
            f.write("#!/bin/bash\nhostname\n")
        job = ["logs/czsl_probe.sh"]
    else:
        job = ["--wrap", "hostname"]
    cmd = (["sbatch", "--parsable", "-J", "czsl_probe", "-o", "/dev/null", "-p", p, "-t", t, "-c", "1"]
           + mem + style["base"] + ([f"--gres={gres}"] if gres else []) + job)
    rc, out, err = run(cmd)
    jid = out.strip().split(";")[0]
    if rc == 0 and jid.isdigit():
        run(["scancel", jid])
        return True
    msg = (err.strip() or out.strip() or "no output").splitlines()[-1]
    with open(ATTEMPTS, "a") as f:
        f.write(" ".join(cmd[5:]) + " -> " + msg + "\n")
    return False


def probe(p, gpu, deep):
    """(style, gres) accepted on partition p, or None. deep: try every style and GPU form."""
    global good
    key = (p, gpu)
    if key in probe_cache:
        return probe_cache[key]
    if good:
        tries = [(good[0], g) for g in ([good[1]] if good[1] else GPU_FORMS)] if gpu else [(good[0], None)]
    elif deep:
        tries = [(st, g) for st in DEEP for g in (GPU_FORMS if gpu else [None])]
    else:
        tries = [(st, "gpu:1" if gpu else None) for st in STYLES[:4]]
    result = None
    for st, g in tries:
        if attempts >= BUDGET:
            break
        if submit_probe(p, st, g):
            result = (st, g)
            break
    probe_cache[key] = result
    if result and not good:
        good = result
    desc = ""
    if result:
        desc = " ".join(result[0]["base"] + [f"--{result[0]['memflag']}"] + ([f"--gres={result[1]}"] if result[1] else [])
                        + (["(script file)"] if result[0].get("script") else []))
    log(f"probe {p} {'GPU' if gpu else 'CPU'}: " + (f"ok ({desc})" if result else "refused"))
    return result


def caps(p, style):
    """time (s), memory (MB) and cpu limits for a job in partition p with this request style"""
    qopt = [x for x in style["base"] if x.startswith("--qos=")]
    qn = qopt[0].split("=", 1)[1] if qopt else (qos_names[0] if len(qos_names) == 1 else None)
    q = qos.get(qn, {})
    t = min(secs(parts[p].get("MaxTime")), secs(q.get("maxwall")))
    mems = [node_mem.get(p, 10 ** 12) * 0.95]
    for field in ("maxtres", "maxtrespu"):
        v = tres(q.get(field), "mem")
        if v and mb(v):
            mems.append(mb(v))
    cpu = tres(q.get("maxtres"), "cpu")
    return t, min(mems), int(cpu) if cpu and cpu.isdigit() else 10 ** 6


def place(name, gpu, want, minimum, mem_list, cpus):
    for i, p in enumerate(cands):
        if gpu and "gres/gpu" not in parts[p].get("TRES", ""):
            continue
        res = probe(p, gpu, deep=(i == 0))
        if res is None:
            continue
        style, gres = res
        tmax, memcap, cpucap = caps(p, style)
        if tmax < secs(minimum):
            continue
        mem = next((m for m in mem_list if mb(m) <= memcap), None)
        if mem is None:
            continue
        c = min(cpus, cpucap)
        memopt = f"--mem-per-cpu={max(1, mb(mem) // c)}M" if style["memflag"] == "mem-per-cpu" else f"--mem={mem}"
        return " ".join(["-p", p, "-t", fmt(min(secs(want), tmax)), "-c", str(c), memopt]
                        + style["base"] + ([f"--gres={gres}"] if gres else []))
    return None


plan = {}
for name, gpu, want, minimum, mem_list, cpus in JOBS:
    chosen = place(name, gpu, want, minimum, mem_list, cpus)
    if chosen is None and not gpu:
        # some sites only accept jobs that ask for a GPU on GPU nodes
        chosen = place(name, True, want, minimum, mem_list, cpus)
    if chosen:
        plan[name] = chosen
        log(f"plan {name}: {chosen}")
    else:
        log(f"plan {name}: NO PARTITION")
log(f"({attempts} test submissions)")

for name, *_ in JOBS:
    if name in plan:
        print(f"{name} {plan[name]}")
