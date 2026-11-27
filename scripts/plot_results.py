from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]
run = sys.argv[1] if len(sys.argv)>1 else 'new_run'
if run not in ('original_run','new_run'): raise SystemExit('Choose original_run or new_run')
folder = root/'results'/run
df = pd.read_csv(folder/'results.csv')
if df.empty or not df['Correctness'].eq('PASSED').all(): raise SystemExit('Invalid or failed results')
plots = folder/'plots'; plots.mkdir(exist_ok=True)
fixed = df[df['Block Size']==256]
fig, ax = plt.subplots(figsize=(8,5))
cpu = fixed.drop_duplicates('Array Size').sort_values('Array Size')
ax.plot(cpu['Array Size'],cpu['CPU Time (ms)'],marker='o',label='CPU')
for name,g in fixed.groupby('Algorithm'):
    g=g.sort_values('Array Size'); ax.plot(g['Array Size'],g['GPU Kernel Time (ms)'],marker='o',label=name)
ax.set(xscale='log',yscale='log',xlabel='Array elements',ylabel='Time (ms)',title='Scan execution time — 256 threads/block'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(plots/'execution_time.png',dpi=200); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5))
n=df['Array Size'].max()
for name,g in df[df['Array Size']==n].groupby('Algorithm'):
    g=g.sort_values('Block Size'); ax.plot(g['Block Size'],g['GPU Kernel Time (ms)'],marker='o',label=name)
ax.set(xlabel='Threads per block',ylabel='Time (ms)',title=f'Block size comparison — N={n:,}'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(plots/'block_size.png',dpi=200); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5))
for name,g in fixed.groupby('Algorithm'):
    g=g.sort_values('Array Size'); ax.plot(g['Array Size'],g['Speedup'],marker='o',label=name)
ax.axhline(1.0,color='gray',linestyle='--',linewidth=1,label='CPU baseline (1.0x)')
ax.set(xscale='log',xlabel='Array elements',ylabel='Speedup (CPU / GPU kernel time)',title='GPU kernel speedup over CPU — 256 threads/block'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(plots/'speedup.png',dpi=200); plt.close(fig)
