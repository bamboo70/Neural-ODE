"""δ 诊断 CSV 的本地分析（仅标准库）：群规模分层、饱和检测、放大效应、发散时序。

数据：results/run_int_attn_diag/diag_attn/stage{1,2}.csv
列：flight,frame,t,n,mds,mdc,mdf,gs,gc,gf,rs,rc,rf,err
  mds/mdc/mdf = mean|δ|（self/conspecific/falcon）；gs/gc/gf = ‖(1+δ)·raw‖；rs/rc/rf = ‖raw‖；err = 位置误差 m
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DIAG = HERE / "results" / "run_int_attn_diag" / "diag_attn"

N_EDGES = [0, 8, 12, 20, 28, 100]
N_LABELS = ["n<=8", "9-12", "13-20", "21-28", "29+"]


def median(xs):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def pct(xs, q):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1)))]


def read_rows(path):
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        out = []
        for r in rd:
            out.append({k: (float(v) if k != "flight" else int(v))
                        for k, v in r.items() if v != ""})
        return out


def bucket(n):
    for i, hi in enumerate(N_EDGES[1:]):
        if n <= hi:
            return N_LABELS[i]
    return N_LABELS[-1]


def main():
    for stage in (1, 2):
        rows = read_rows(DIAG / f"stage{stage}.csv")
        by_flight = defaultdict(list)
        for r in rows:
            by_flight[r["flight"]].append(r)
        print(f"\n===== stage{stage} ({len(rows)} rows) =====")
        print("flight  n_frames  med_n  mdc_med  mdc_p90  mdf_med  mdf_p90  "
              "err_med(m)  err_last(m)")
        for fid in sorted(by_flight):
            a = by_flight[fid]
            print(f"  {fid:>3}  {len(a):>6}  {median([r['n'] for r in a]):>5.0f}  "
                  f"{median([r['mdc'] for r in a]):>7.3f}  "
                  f"{pct([r['mdc'] for r in a], .9):>7.3f}  "
                  f"{median([r['mdf'] for r in a]):>7.3f}  "
                  f"{pct([r['mdf'] for r in a], .9):>7.3f}  "
                  f"{median([r['err'] for r in a]):>8.1f}  "
                  f"{median([r['err'] for r in a[len(a)//2:]]):>9.1f}")
        print("\n  n-bucket -> mdc med / mdf med / gc:rc ratio (per bucket)")
        buck = defaultdict(lambda: defaultdict(list))
        for r in rows:
            b = bucket(r["n"])
            buck[b]["mdc"].append(r["mdc"])
            buck[b]["mdf"].append(r["mdf"])
            buck[b]["gcr"].append(
                r["gc"] / r["rc"] if r.get("rc", 0) > 1e-6 else float("nan"))
            buck[b]["gsr"].append(
                r["gs"] / r["rs"] if r.get("rs", 0) > 1e-6 else float("nan"))
        for b in N_LABELS:
            if b not in buck:
                continue
            print(f"  {b:>6}: mdc {median(buck[b]['mdc']):.3f}  "
                  f"mdf {median(buck[b]['mdf']):.3f}  "
                  f"gc/rc {median(buck[b]['gcr']):.3f}  "
                  f"gs/rs {median(buck[b]['gsr']):.3f}  "
                  f"(n_buck={len(buck[b]['mdc'])})")
        print("\n  |delta| saturation: mdc p95/p99/max (tanh cap = 1.0)")
        for fid in sorted(by_flight):
            a = by_flight[fid]
            print(f"  {fid:>3}: p95 {pct([r['mdc'] for r in a], .95):.3f}  "
                  f"p99 {pct([r['mdc'] for r in a], .99):.3f}  "
                  f"max {max(r['mdc'] for r in a):.3f}")
        print("\n  timeline (every 20th frame): fid t n mdc mdf err")
        for fid in sorted(by_flight):
            a = by_flight[fid]
            for r in a[::20]:
                print(f"  {fid:>3} t={r['t']:>5.0f} n={r['n']:>3.0f} "
                      f"mdc={r['mdc']:.3f} mdf={r['mdf']:.3f} "
                      f"err={r['err']:>7.1f}")


if __name__ == "__main__":
    main()
