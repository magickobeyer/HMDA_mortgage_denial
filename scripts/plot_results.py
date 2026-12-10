"""Generate report-aligned figures. Run: python scripts/plot_results.py --repo /path/to/HMDA_mortgage_denial-main
Model estimates are transcribed from Group_8_Project_Report.pdf tables 4, 5, 7, 8 (Dec 9 draft), not refitted.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
P=argparse.ArgumentParser(); P.add_argument('--repo',type=Path,default=Path('.')); P.add_argument('--output',type=Path,default=Path(__file__).resolve().parent.parent/'figures'); args=P.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#26364b','xtick.color':'#26364b','ytick.color':'#26364b','axes.edgecolor':'#aab4c0','pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white'})
colors=['#176B87','#B65D16','#5964A8']; markers=['o','s','D']; programs=['Conventional','FHA','VA']
def canvas(title,subtitle,footer):
    fig,ax=plt.subplots(figsize=(11,6.4)); fig.subplots_adjust(left=.12,right=.95,top=.77,bottom=.19)
    fig.text(.065,.94,title,fontsize=22,weight='bold',color='#13263b'); fig.text(.065,.882,subtitle,fontsize=12,color='#475569'); fig.text(.065,.048,footer,fontsize=9.5,color='#475569'); ax.set_axisbelow(True); return fig,ax
def save(fig,name):
    for ext in ['png','pdf']: fig.savefig(args.output/f'{name}.{ext}',dpi=300)
    plt.close(fig)
def series(ax,data,labels,names,percent=True):
    x=np.arange(len(labels)); a=np.array(data)
    for j,name in enumerate(names):
        v,lo,hi=a[j].T; ax.errorbar(x+(j-1)*.08,v,yerr=[v-lo,hi-v],color=colors[j],marker=markers[j],markersize=6,linewidth=2,capsize=3,label=name)
    ax.set_xticks(x,labels); ax.grid(axis='y',alpha=.2); ax.legend(loc='upper left',frameon=False,ncol=3,bbox_to_anchor=(0,1.12)); ax.set_ylim(0,105)
    if percent: ax.yaxis.set_major_formatter(PercentFormatter(100))
# Table 5: final M7 standardized probabilities, clustered 95% confidence intervals.
h1=[[(6.5,4.9,8.6),(3.6,3,4.2),(3.4,2.9,4.1),(3.9,3.3,4.7),(4.3,3.6,5.3),(4.5,3.8,5.4),(73.9,64.9,81.3),(95.3,92.1,97.2)],[(7.3,2.7,18.4),(4.3,3.3,5.7),(4.6,3.5,5.9),(5,4.1,6.1),(4.4,3.6,5.3),(5.4,4.5,6.4),(7.1,5.7,8.8),(98.3,96,99.3)],[(7.9,3.3,17.5),(4.4,2.7,7.1),(3.7,2.5,5.4),(4,2.7,5.8),(3.3,2.5,4.3),(4.1,2.8,5.7),(4.9,3.6,6.6),(35.8,29.1,43.1)]]
fig,ax=canvas('Denial risk rises differently by loan program','H1  |  Standardized denial probabilities from the final logistic model','Source: Group 8 report, Table 5. Error bars: lender-clustered 95% CIs. Ordered DTI bands; not a continuous scale.')
series(ax,h1,['<20%','20–<30%','30–<36%','36–39%','40–44%','45–49%','50–60%','>60%'],programs); ax.axvline(5.5,ls='--',color='#8896a5',lw=1); ax.set_ylabel('Predicted denial probability'); ax.set_xlabel('Reported debt-to-income band'); save(fig,'01_h1_adjusted_denial')
# Table 7: common sample, three specifications.
h2=np.array([[(8.2,5.5,11),(3.6,1.3,6),(2.6,1.2,3.9),(4.3,3.3,5.4)],[(2.7,1.3,4.1),(1.7,.1,3.2),(1,0,2),(1.6,1.1,2)],[(2.5,1.2,3.8),(1.7,.3,3),(.7,-.2,1.5),(1.6,1.2,1.9)]])
fig,ax=canvas('Demographic gaps narrow after adjustment','H2  |  Standardized denial gaps under three model specifications','Source: Group 8 report, Table 7; N = 76,803. Error bars: 95% CIs. Associations are not causal evidence.')
fig.subplots_adjust(left=.31); y=np.arange(4)[::-1]
for j,name in enumerate(['Race + ethnicity only','Adjusted controls','+ Lender fixed effects']):
    v,lo,hi=h2[j].T; ax.errorbar(v,y+(1-j)*.21,xerr=[v-lo,hi-v],fmt=markers[j],color=colors[j],capsize=3,markersize=7,label=name)
ax.set_yticks(y,['Black vs. White','AIAN vs. White','Asian vs. White','Hispanic vs. non-Hispanic']); ax.axvline(0,color='#64748b',lw=1,ls='--'); ax.set_xlim(-.8,11.7); ax.set_ylim(-.5,3.55); ax.set_xlabel('Denial probability gap (percentage points)'); ax.grid(axis='x',alpha=.2); ax.legend(loc='upper left',bbox_to_anchor=(-.35,1.13),ncol=3,frameon=False,fontsize=10); save(fig,'02_h2_demographic_gaps')
# Table 8: model conditional on denial.
h3=np.array([[(7.4,5.1,10.7),(23.8,19.3,29.1),(88.6,82.4,92.8),(92.8,88.6,95.5)],[(6.8,4.6,10.1),(23.9,19.3,29.3),(52.7,47.7,57.7),(91.2,84.1,95.3)],[(5.6,2.5,12.2),(17.9,9.4,31.5),(35.6,27.3,44.9),(78.3,68.9,85.5)]])
fig,ax=canvas('DTI is cited more often at high debt burdens','H3  |  Standardized DTI citation probability among denied applications','Source: Group 8 report, Table 8. Error bars: lender-clustered 95% CIs. Lender-stated reasons, conditional on denial.')
series(ax,h3,['Below 45%','45–49%','50–60%','Above 60%'],programs); ax.set_ylabel('Probability DTI is cited'); ax.set_xlabel('Reported debt-to-income band'); save(fig,'03_h3_dti_citation')
# Table 4: comparable lender-grouped out-of-fold metrics.
fig,ax=canvas('Interaction model improves predictive performance','Lender-grouped five-fold cross-validation  |  Higher scores are better','Source: Group 8 report, Table 4. PR-AUC is especially informative for the 7.39% denial outcome.')
models=['Base rate','M1: DTI + program','M2b: Add controls','M3: Add interaction','M7: Final logistic','Gradient boosting']; auc=[.5,.713,.738,.758,.768,.780]; pr=[.074,.447,.452,.484,.497,.514]; y=np.arange(len(models))[::-1]; fig.subplots_adjust(left=.29)
for j,(vals,label) in enumerate([(auc,'ROC-AUC'),(pr,'PR-AUC')]):
    b=ax.barh(y+(.18 if j==0 else -.18),vals,height=.32,color=colors[j],label=label); ax.bar_label(b,fmt='%.3f',padding=4,fontsize=10)
ax.set_yticks(y,models); ax.set_xlim(0,.91); ax.set_xlabel('Out-of-fold score'); ax.grid(axis='x',alpha=.2); ax.legend(loc='upper right',bbox_to_anchor=(1,1.12),ncol=2,frameon=False); save(fig,'04_model_performance')
# Independently verify report analysis sample and nonexclusive reasons against processed records.
cols=['denied','applicant_age','ltv_numeric']+[f'denial_reason-{j}' for j in range(1,5)]
d=pd.read_csv(args.repo/'data/processed/hmda_az_2025_complete_case.csv',usecols=cols,low_memory=False); d=d[(d.applicant_age.astype(str)!='8888')&(d.ltv_numeric<=150)]; denied=d[d.denied==1]; print(f'Analysis sample: {len(d):,}; denied: {len(denied):,}'); reasons=['Debt-to-income ratio','Employment history','Credit history','Collateral','Insufficient cash','Unverifiable information','Credit application incomplete','Mortgage insurance denied','Other']; counts=[(denied[cols[3:]]==i).any(axis=1).sum() for i in range(1,10)]; result=pd.DataFrame({'reason':reasons,'count':counts}); result['percent']=100*result['count']/len(denied); result=result.sort_values('percent'); result.to_csv(args.output/'05_denial_reason_counts.csv',index=False)
fig,ax=canvas('Debt burden dominates reported denial reasons','Descriptive analysis  |  Share of denied applications citing each reason',f'Source: processed HMDA records after report exclusions; {len(denied):,} denials. Reasons are nonexclusive and need not sum to 100%.'); fig.subplots_adjust(left=.32)
b=ax.barh(result.reason,result.percent,color=[colors[0] if x=='Debt-to-income ratio' else '#a6b6c6' for x in result.reason]); ax.bar_label(b,labels=[f'{p:.1f}%' for p in result.percent],padding=5,fontsize=10); ax.set_xlim(0,56); ax.xaxis.set_major_formatter(PercentFormatter(100)); ax.set_xlabel('Share of denied applications'); ax.grid(axis='x',alpha=.2); save(fig,'05_reported_denial_reasons')
