"""Export final-article figure data and the inline numerical table from frozen evidence."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import asset_functions as a

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ['ReD_q28','GoE_q6','GoE_q28','ReD_q6']
ARMS = ['RD_WR','2CNF_M0','RD_PERM','LP_RESTRICTED','BOX_M0','CDIOC']
NAMES = dict(a.ARM_NAME, BOX_M0='Marginal interval')
COLORS = dict(a.COLOR, BOX_M0='#777771', CDIOC='#a6a6a0')


def csv_file(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def export(out):
    t = json.loads((ROOT/'reference/test_results.json').read_text())
    r = json.loads((ROOT/'reference/manuscript_numbers.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for track in TRACKS:
        for arm in ARMS:
            for eps in reversed(a.EPS):
                s = a.summ(t, track, arm, eps)
                rows.append(dict(track=a.TRACK_NAME[track], method=NAMES[arm], nominal_coverage=1-float(eps),
                                 achieved_coverage=s['coverage_cluster_weighted'], coverage_low=s['coverage_ci95'][0],
                                 coverage_high=s['coverage_ci95'][1], mean_log2_size=s['mean_log2_size'],
                                 size_low=s['log2_size_ci95'][0], size_high=s['log2_size_ci95'][1]))
    csv_file(out/'fig2_frontier_data.csv', rows)
    ratios = []
    for track in TRACKS:
        for arm in a.PRIMARY_COMPARATORS:
            c = a.contrast(t, track, arm)
            ratios.append(dict(track=a.TRACK_NAME[track], comparator=NAMES[arm], ratio=c['geometric_mean_size_ratio'],
                               mean_bits=c['mean']))
    csv_file(out/'fig1_ratio_data.csv', ratios)
    table = []
    for track in a.NLP:
        s = r['descriptive.clause_structure'][track]
        table.append(dict(track=a.TRACK_NAME[track], quadratic_free_labels=s['RD_WR']['mean_gap'],
                          quadratic_exclusions=s['RD_WR']['mean_gap_2clauses'], additive_free_labels=s['2CNF_M0']['mean_gap'],
                          additive_exclusions=s['2CNF_M0']['mean_gap_2clauses']))
    csv_file(out/'table7_clause_structure.csv', table)
    c = a.contrast(t, 'ReD_q28', '2CNF_M0')
    A = a.summ(t,'ReD_q28','RD_WR','0.10'); B = a.summ(t,'ReD_q28','2CNF_M0','0.10'); C = a.summ(t,'ReD_q28','RD_WR','0.05')
    data = {'paired_contrast_90_target':c,'operating_points':{k:{'coverage':s['coverage_cluster_weighted'],'bits':s['mean_log2_size']} for k,s in [('A',A),('B',B),('C',C)]},
            'ratio_B_to_C':2**(B['mean_log2_size']-C['mean_log2_size'])}
    (out/'fig2_registered_contrast.json').write_text(json.dumps(data,indent=2)+'\n')
    x = r['descriptive.goe_q6_example']
    example = {k:x[k] for k in ('a','b','fixed_false','forbidden_union','third','quadratic_size','interval_projection_size','n_raters')}
    example['rater_counts'] = json.loads((ROOT/'reference/example_rater_counts.json').read_text())
    if sum(example['rater_counts'].values()) != example['n_raters']:
        raise ValueError('Example annotation count mismatch')
    (out/'fig3_example.json').write_text(json.dumps(example,indent=2)+'\n')
    return t, rows, table, example, data


def frontier(t, out):
    with plt.rc_context({'font.family':'DejaVu Serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False}):
        fig = plt.figure(figsize=(8,6.25), layout='constrained')
        grid = fig.add_gridspec(2,3,height_ratios=(1.6,1))
        axes = [fig.add_subplot(grid[0,:]),*[fig.add_subplot(grid[1,i]) for i in range(3)]]
        for i,(ax,track) in enumerate(zip(axes,TRACKS)):
            for target in (.8,.85,.9,.95):
                ax.axvline(target, color='#aaa9a3', lw=.7, ls='--', zorder=1)
            for arm in ARMS:
                s = [a.summ(t,track,arm,eps) for eps in reversed(a.EPS)]
                x=np.asarray([z['coverage_cluster_weighted'] for z in s]); y=np.asarray([z['mean_log2_size'] for z in s])
                xe=np.asarray([z['coverage_ci95'] for z in s]).T; ye=np.asarray([z['log2_size_ci95'] for z in s]).T
                ax.errorbar(x,y,xerr=np.maximum(0,np.vstack((x-xe[0],xe[1]-x))),yerr=np.maximum(0,np.vstack((y-ye[0],ye[1]-y))),
                            color=COLORS[arm], marker=a.MARKER[arm], label=NAMES[arm], lw=2.1 if arm=='RD_WR' else 1,
                            ls={'RD_PERM':'--','LP_RESTRICTED':'-.','BOX_M0':'--','CDIOC':':'}.get(arm,'-'), ms=4, capsize=1.7)
            ax.set_title(f'({chr(97+i)}) {a.TRACK_NAME[track]}',loc='left')
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.grid(axis='y',alpha=.2)
            ax.set_xlabel('Achieved coverage');ax.set_ylabel('Mean log₂ set size (bits)')
        ax=axes[0]
        for lab,arm,eps,offset in [('A','RD_WR','0.10',(0,-17)),('B','2CNF_M0','0.10',(0,12)),('C','RD_WR','0.05',(0,-17))]:
            s=a.summ(t,'ReD_q28',arm,eps);ax.annotate(lab,(s['coverage_cluster_weighted'],s['mean_log2_size']),xytext=offset,textcoords='offset points',ha='center',weight='bold',color=COLORS[arm])
        ax.legend(loc='lower right',ncol=2,fontsize=7,frameon=False)
        fig.savefig(out/'frontier_diagnostic.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None});plt.close(fig)


def example_plot(example, out):
    from matplotlib.patches import FancyBboxPatch
    with plt.rc_context({'font.family':'DejaVu Serif','font.size':10}):
        fig,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
        for ax,method,count,quad in zip(axs,('Interval projection','Quadratic 2-CNF'),(example['interval_projection_size'],example['quadratic_size']),(False,True)):
            ax.set(xlim=(0,2),ylim=(0,2.7),aspect='equal');ax.axis('off');ax.set_title(method,loc='left',weight='bold')
            for j,lab in enumerate(('No tracked label','Neutral','Disapproval','Both labels')):
                x=j%2;y=1.25-j//2;bad=j==3
                ax.add_patch(FancyBboxPatch((x+.04,y+.04),.92,.83,boxstyle='round,pad=.02',fc='#fae8e4' if bad else '#eaf1fa',ec='#be2522' if bad else '#84acd9',ls='--' if bad else '-'))
                ax.text(x+.5,y+.58,lab,ha='center',fontsize=8,weight='bold')
                n = example['rater_counts'][('no_tracked_label','neutral_only','disapproval_only','both_labels')[j]]
                state = ('Excluded' if quad else 'Admitted') if bad else 'Admitted'
                ax.text(x+.5,y+.27,f'{n} rater'+('s' if n != 1 else '')+f' · {state}',ha='center',fontsize=7,color='#9d211c' if bad else '#2366a5')
            ax.text(.04,.05,f'{count} label vectors · {np.log2(count):.2f} bits',weight='bold',fontsize=9)
        fig.savefig(out/'example_diagnostic.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None});plt.close(fig)


def main(out):
    t, rows, table, example, data = export(out)
    frontier(t,out);example_plot(example,out)
    print(f'PASS: {len(rows)} frontier points, {len(table)} clause-structure rows and registered example exported')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'outputs/publication');main(p.parse_args().out)
