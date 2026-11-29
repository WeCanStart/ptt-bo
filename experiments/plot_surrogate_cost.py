"""Plot measured d=10 isolated fit+first prediction and process memory."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('summary',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args = ap.parse_args()
    with args.summary.open(encoding='utf-8',newline='') as f:
        rows = list(csv.DictReader(f))
    styles = {'ptt_fixed':('PTT, fixed beta','#2864b8','o'),
              'ptt_cv':('PTT, beta CV','#53a0d8','s'),
              'gp_fixed':('GP, fixed hyperparameters','#df8536','^'),
              'gp_fit':('GP, optimized hyperparameters','#ba3e39','D')}
    fig, axes = plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for method,(label,color,marker) in styles.items():
        group = sorted((r for r in rows if r['d']=='10' and r['method']==method),key=lambda r:int(r['n']))
        x = [int(r['n']) for r in group]
        for ax,metric in zip(axes,('fit_plus_first_seconds','peak_increment_mib')):
            y = [float(r[metric+'_median']) for r in group]
            low = [m-float(r[metric+'_min']) for m,r in zip(y,group)]
            high = [float(r[metric+'_max'])-m for m,r in zip(y,group)]
            ax.errorbar(x,y,yerr=[low,high],color=color,marker=marker,label=label,
                        linewidth=1.5,capsize=2,markersize=4)
    for ax in axes:
        ax.set_xscale('log'); ax.grid(alpha=.22); ax.set_xlabel('Training observations n')
        ax.set_xticks([20,40,150,500,1000],['20','40','150','500','1000'])
    axes[0].set_yscale('log'); axes[0].set_ylabel('Fit + first prediction, seconds')
    axes[1].set_ylabel('Peak working-set increment, MiB')
    axes[0].set_title('Time to 64 predictions')
    axes[1].set_title('Approximate process memory increment')
    axes[0].legend(fontsize=8,loc='upper left')
    fig.suptitle('Rosenbrock d=10, CPU, one thread; median and range of 3 runs',fontsize=11)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180); plt.close(fig)


if __name__ == '__main__':
    main()
