"""Verify the submitted measurements and regenerate the figures (Python 3 + matplotlib)."""
import collections, csv, json, math, statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1]
results = root / 'results'
figures = results / 'figures'
figures.mkdir(exist_ok=True)
methods = {'pthread': ('C / pthreads', 48, '#2667a6'), 'openmp': ('C / OpenMP', 48, '#a64c14'),
           'c_mpi': ('C / MPI', 112, '#087f6c'), 'python_mpi': ('Python / MPI', 112, '#85469d')}
groups = collections.defaultdict(list)
records = []
for name in ('threads', 'c1', 'py1', 'c2', 'py2'):
    rows = [json.loads(l) for l in (results / (name+'.jsonl')).read_text().splitlines()]
    log = next((root/'logs').glob(name+'-*.log'))
    logged = [json.loads(l) for l in log.read_text().splitlines() if l.startswith('{"method"')]
    assert rows == logged, name
    assert 'SUCCESS '+name in log.read_text()
    for r in rows:
        assert r['converged'] is True and r['iterations']==854 and r['tol']==1e-8 and r['maxit']==10000
        assert r['n']==262144 and r['nnz']==1308672 and r['matrix']=='poisson_512.csr'
        assert 0<=r['relative_residual']<=r['tol'] and 0<r['seconds']<math.inf
        groups[r['method'],r['workers']].append(r)
        records.append(r)
expected={(m,p,i) for m,(_,n,_) in methods.items() for p in range(1,n+1) for i in range(1,6)}
assert len(records)==len(expected)==1600
assert {(r['method'],r['workers'],r['repetition']) for r in records}==expected
table = list(csv.DictReader((results/'scaling.csv').open()))
assert len(table)==len(groups)==320
assert {(r['method'],int(r['workers'])) for r in table}==set(groups)
for row in table:
    m,p=row['method'],int(row['workers'])
    rr=groups[m,p]
    times=[r['seconds'] for r in rr]
    t1=statistics.median(r['seconds'] for r in groups[m,1])
    t=statistics.median(times)
    assert int(row['runs'])==5
    assert int(row['min_iter'])==int(row['max_iter'])==854
    for field,v in [('median_s',t),('min_s',min(times)),('max_s',max(times)),('speedup',t1/t),('efficiency',t1/t/p),('max_residual',max(r['relative_residual'] for r in rr))]:
        assert math.isclose(float(row[field]),v,rel_tol=1e-12), (m,p,field)
tests=json.loads((results/'tests/summary.json').read_text())
assert len(tests)==64 and all(t['passed'] is True for t in tests)
print('Verified: 1600 measurements, 320 groups, 64 checks; logs and CSV consistent.')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','axes.labelcolor':'#26384c','xtick.color':'#26384c','ytick.color':'#26384c'})
def save(fig,name):
    fig.savefig(figures/(name+'.png'),dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
for field,title,label in [('median_s','Время решения','Время, с (лог. шкала)'),('speedup','Ускорение','S(p)'),('efficiency','Параллельная эффективность','E(p)')]:
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.6),layout='constrained')
    fig.suptitle(title,fontsize=15,fontweight='bold',color='#162844')
    for ax,keys,sub,lim in zip(axes,[['pthread','openmp'],['c_mpi','python_mpi']],['Потоки · 1 узел','MPI · 1–2 узла'],[48,112]):
        ax.set_title(sub,loc='left',fontsize=11)
        ax.grid(alpha=.22)
        ax.axvline(28,color='#64748b',ls=':',lw=1,label='28 физ. ядер')
        if lim==112:
            ax.axvline(56.5,color='#64748b',ls='--',lw=1,label='Переход к 2 узлам')
            ax.axvspan(56.5,112.5,color='#edf4f8',alpha=.7,zorder=0)
        if field=='speedup':
            ax.plot([1,lim],[1,lim],ls='--',color='#94a3b8',lw=1,label='Идеальное ускорение')
        if field=='efficiency':
            ax.axhline(1,ls='--',color='#94a3b8',lw=1,label='100%')
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if field=='median_s':ax.set_yscale('log')
        for m in keys:
            name,_,color=methods[m]
            rr=sorted([r for r in table if r['method']==m],key=lambda r:int(r['workers']))
            x=[int(r['workers']) for r in rr]
            y=[float(r[field]) for r in rr]
            ax.plot(x,y,color=color,lw=1.6,marker='o',ms=2.3,label=name)
            if field=='median_s':ax.fill_between(x,[float(r['min_s']) for r in rr],[float(r['max_s']) for r in rr],color=color,alpha=.15)
        ax.set_xlim(0,lim+1)
        ax.set_xlabel('Число потоков' if lim==48 else 'Число MPI-процессов')
        ax.set_ylabel(label)
        ax.legend(loc='best',fontsize=7.6,frameon=False)
    save(fig,field)
quick=[json.loads(l) for l in (results/'quick.jsonl').read_text().splitlines()]
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
labels=['C · 1','C · 4','Python · 1','Python · 4']
for j,v in enumerate(['original','halo']):
    values=[statistics.median(r['seconds'] for r in quick if r['method']==m and r['workers']==p and r['variant']==v) for m in ['c_mpi','python_mpi'] for p in [1,4]]
    bars=ax.bar([i+(j-.5)*.32 for i in range(4)],values,.32,color=['#64748b','#087f6c'][j],label=['Allgatherv','Halo Exchange'][j])
    ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
ax.set_xticks(range(4),labels); ax.set_ylim(0,3.8);ax.set_ylabel('Медиана, с');ax.set_title('Контрольный эксперимент · одинаковая привязка к ядрам',loc='left');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
save(fig,'mpi_comparison')
profiles=[json.loads(l) for l in (root/'logs/quick-9665613.log').read_text().splitlines() if l.startswith('{"profile":true')]
fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
for p in (1,4):
    row=sorted((r for r in profiles if r['workers']==p),key=lambda r:r['total_s'])[1]
    left=0
    for field,name,color in [('spmv_s','SpMV','#2667a6'),('allgatherv_s','Allgatherv','#a64c14'),('allreduce_s','Allreduce','#85469d'),('other_s','Прочее','#94a3b8')]:
        v=row[field]
        ax.barh(str(p),v,left=left,color=color,label=name if p==1 else None)
        left+=v
    ax.text(left+.03,str(p),f"{row['total_s']:.3f} с",va='center',fontsize=10)
ax.set_xlim(0,2.7);ax.set_xlabel('Время, с');ax.set_ylabel('MPI-процессы');ax.set_title('Исходная C MPI · профиль медианного запуска',loc='left');ax.legend(ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.19));ax.grid(axis='x',alpha=.2)
save(fig,'mpi_profile')
