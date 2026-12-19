"""Воспроизводимый анализ аренды Санкт-Петербурга. Запуск: python pipeline.py input.xlsx --out results"""
import argparse,csv,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import stats,special
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from read_data import load
NAMES=['Расстояние до метро','Расстояние до центра','Количество остановок','Количество объявлений','Стоимость аренды','Аренда за м²','Год постройки','Количество комнат','Количество фотографий','Срок размещения','Этаж квартиры','Этажность дома','Доля собственников']; COLS=list('DEFGHIJKLNOPQ'); BLUE='#156082'; ORANGE='#ed7d31'; GREEN='#196b24'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.grid':True,'grid.alpha':.22,'figure.dpi':150})
def clean(x):
 if isinstance(x,np.ndarray): return clean(x.tolist())
 if isinstance(x,np.generic): return clean(x.item())
 if isinstance(x,float) and not math.isfinite(x): return None
 if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)): return [clean(v) for v in x]
 return x
def write_csv(path,rows):
 with open(path,'w',encoding='utf-8-sig',newline='') as f: csv.writer(f,delimiter=';').writerows(clean(rows))
def fit(m,x,y):
 if m=='Линейная': a,b=np.polyfit(x,y,1);return lambda z:a*z+b,[a,b]
 if m=='Логарифмическая': a,b=np.polyfit(np.log(x),y,1);return lambda z:a*np.log(z)+b,[a,b]
 if m=='Экспоненциальная': a,b=np.polyfit(x,np.log(y),1);return lambda z:np.exp(b+a*z),[np.exp(b),a]
 if m=='Степенная': a,b=np.polyfit(np.log(x),np.log(y),1);return lambda z:np.exp(b)*z**a,[np.exp(b),a]
 if m=='Полиномиальная': p=np.polyfit(x,y,2);return lambda z:np.polyval(p,z),p
 if m=='Наивная': return lambda z:np.full(np.shape(z),y[-1],float),[y[-1]]
def score(y,p): return [1-np.sum((y-p)**2)/np.sum((y-y.mean())**2),np.sqrt(np.mean((y-p)**2)),np.mean(np.abs(y-p))]
def lloyd(z,centers):
 hist=[];centers=centers.copy()
 for i in range(1,501):
  d=np.linalg.norm(z[:,None,:]-centers[None,:,:],axis=2);lab=d.argmin(1);new=np.array([z[lab==k].mean(0) if np.any(lab==k) else centers[k] for k in range(len(centers))]);shift=np.linalg.norm(new-centers,axis=1);hist.append([i,*shift,np.sum(d.min(1)**2)]);centers=new
  if shift.max()<1e-6:break
 else:raise RuntimeError('No convergence')
 d=np.linalg.norm(z[:,None,:]-centers[None,:,:],axis=2);return centers,d.argmin(1),d,hist
def main(path,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True); rows,annual,valid,periods=load(path);x=np.array([[r[c] for c in COLS] for r in valid]);y=x[:,4];distance=x[:,1];n=len(y)
 def save(name):plt.tight_layout();plt.savefig(out/(name+'.png'),bbox_inches='tight');plt.close()
 desc=[]
 for j,c in enumerate(COLS):
  a=x[:,j];q=np.percentile(a,[0,5,10,25,50,75,90,95,100]);mad=np.median(abs(a-q[4]));jb=stats.jarque_bera(a);desc.append([NAMES[j],stats.mode(a,keepdims=False).mode,*q,a.mean(),np.ptp(a),a.var(ddof=1),a.std(ddof=1),a.std(ddof=1)/a.mean() if c!='J' else None,q[5]-q[3],stats.skew(a,bias=False),stats.kurtosis(a,bias=False),mad,mad*1.4826,jb.statistic,jb.pvalue])
 dh=['Признак','Мода','Min','P5','P10','Q1','Медиана','Q3','P90','P95','Max','Среднее','Размах','Дисперсия','СКО','CV','IQR','Асимметрия','Эксцесс','MAD','NMAD','JB','p']
 corr=[]
 for j in range(len(COLS)):
  if j==4:continue
  p=stats.pearsonr(x[:,j],y);s=stats.spearmanr(x[:,j],y);corr.append([NAMES[j],p.statistic,p.pvalue,s.statistic,s.pvalue])
 pear=np.corrcoef(x.T);spear=stats.spearmanr(x,axis=0).statistic
 models=['Линейная','Логарифмическая','Экспоненциальная','Степенная','Полиномиальная'];reg=[];cv=KFold(5,shuffle=True,random_state=42)
 for m in models:
  f,c=fit(m,distance,y);oof=np.empty(n)
  for tr,te in cv.split(distance):oof[te]=fit(m,distance[tr],y[tr])[0](distance[te])
  reg.append([m,*score(y,f(distance)),*score(y,oof),list(c)])
 chosen=min(reg,key=lambda r:r[5])[0];f,coef=fit(chosen,distance,y);forecast=[[i,float(f(np.array([i]))[0])] for i in [1000,5000,10000,15000,20000,25000,30000]]
 g=[np.array([r['H'] for r in valid if r.get('M')==k]) for k in ["['cosmetic']","['design']","['euro']"]];an=stats.f_oneway(*g);lev=stats.levene(*g,center='median');kr=stats.kruskal(*g);ng=np.array([len(a) for a in g]);mg=np.array([a.mean() for a in g]);vg=np.array([a.var(ddof=1) for a in g]);w=ng/vg;k=len(g);wt=w.sum();B=np.sum((1-w/wt)**2/(ng-1));wf=(np.sum(w*(mg-np.sum(w*mg)/wt)**2)/(k-1))/(1+2*(k-2)/(k*k-1)*B);df2=(k*k-1)/(3*B);wp=stats.f.sf(wf,k-1,df2);grand=np.concatenate(g).mean();ssb=np.sum(ng*(mg-grand)**2);sst=sum(np.sum((a-grand)**2) for a in g)
 anova={'groups':[[label,len(a),a.mean(),a.var(ddof=1),np.median(a),stats.jarque_bera(a).pvalue] for label,a in zip(['Косметический','Дизайнерский','Евроремонт'],g)],'F':an.statistic,'p':an.pvalue,'Fcrit':stats.f.ppf(.95,2,ng.sum()-3),'levene':[lev.statistic,lev.pvalue],'welch':[wf,df2,wp],'kruskal':[kr.statistic,kr.pvalue],'eta2':ssb/sst}
 X=x[:,[4,0,1,7]];z=(X-X.mean(0))/X.std(0,ddof=1);centers,lab,dist,hist=lloyd(z,z[[2,9,5]]);names=['Бюджетное жильё на периферии','Средний ценовой сегмент','Дорогое жильё ближе к центру'];cluster=[[i+1,int((lab==i).sum()),float((lab==i).mean()),*X[lab==i].mean(0),names[i]] for i in range(3)];kval=[]
 for k in range(2,7):
  km=KMeans(n_clusters=k,n_init=20,random_state=42).fit(z);kval.append([k,km.inertia_,silhouette_score(z,km.labels_)])
 sil=silhouette_score(z,lab)
 per=sorted(periods);maps=[{r['B']:r['H'] for r in periods[p]} for p in per];common=sorted(set.intersection(*(set(m) for m in maps)));panel=np.array([[m[b] for b in common] for m in maps]);t=np.arange(1,7,dtype=float);means=panel.mean(1);sd=panel.std(1,ddof=1);nn=len(common);labels_t=[p[0][5:]+'–'+p[1][5:]+'.2025' for p in per]
 dyn=[[labels_t[i],nn,m,m-means[0],None if i==0 else m-means[i-1],m/means[0]*100,None if i==0 else m/means[i-1]*100,None if i==0 else (m/means[i-1]-1)*100] for i,m in enumerate(means)]
 tm=['Наивная',*models];trmodel=[]
 for m in tm:
  trf,_=fit(m,t[:4],means[:4]);err=score(means[4:],trf(t[4:]));ff,cc=fit(m,t,means);trmodel.append([m,*score(means,ff(t)),err[1],err[2],float(ff(np.array([7.]))[0]),list(cc)])
 best=min(trmodel,key=lambda r:r[4])[0];tf,tc=fit(best,t,means);nextv=float(tf(np.array([7.]))[0]);c4=math.exp(.5*math.log(2/(nn-1))+special.gammaln(nn/2)-special.gammaln((nn-1)/2));A3=3/(c4*math.sqrt(nn));B3=max(0,1-3*math.sqrt(1-c4*c4)/c4);B4=1+3*math.sqrt(1-c4*c4)/c4;xb=means.mean();sb=sd.mean();xl=xb-A3*sb;xu=xb+A3*sb;sl=B3*sb;su=B4*sb
 low,high=30000,60000;pooled=panel.ravel();s=pooled.std(ddof=1);mu=pooled.mean();sw=sb/c4;cp=(high-low)/(6*sw);cpk=min(high-mu,mu-low)/(3*sw);pp=(high-low)/(6*s);ppk=min(high-mu,mu-low)/(3*s);outside=(pooled<low)|(pooled>high);p=outside.mean();pc=((panel<low)|(panel>high)).mean(1);pl=max(0,p-3*math.sqrt(p*(1-p)/nn));pu=min(1,p+3*math.sqrt(p*(1-p)/nn));pareto=sorted([['Менее 25 тыс.',int((pooled<25000).sum())],['25–30 тыс.',int(((pooled>=25000)&(pooled<30000)).sum())],['60–80 тыс.',int(((pooled>60000)&(pooled<=80000)).sum())],['Более 80 тыс.',int((pooled>80000).sum())]],key=lambda r:-r[1]);cum=0
 for a in pareto:cum+=a[1];a.extend([a[1]/outside.sum(),cum/outside.sum()])
 quality={'rows':[[labels_t[i],nn,means[i],xl,xb,xu,sd[i],sl,sb,su,pc[i],pl,p,pu] for i in range(6)],'limits':[xl,xb,xu,sl,sb,su,pl,p,pu],'cp':cp,'cpk':cpk,'pp':pp,'ppk':ppk,'outside':int(outside.sum()),'total':len(pooled),'share':p,'spec':[low,high],'pareto':pareto,'x_out':int(((means<xl)|(means>xu)).sum()),'s_out':int(((sd<sl)|(sd>su)).sum()),'p_out':int(((pc<pl)|(pc>pu)).sum()),'c4':c4,'A3':A3,'B3':B3,'B4':B4}
 for j,name in enumerate(NAMES):
  plt.figure(figsize=(5,2.7));plt.hist(x[:,j],bins=14,color=BLUE,edgecolor='white');plt.xlabel(name);plt.ylabel('Частота');save('freq_'+COLS[j])
 plt.figure(figsize=(7,3.2));plt.boxplot(y,vert=False);plt.xlabel('Стоимость аренды, руб.');save('box_price')
 fig,ax=plt.subplots(figsize=(7,3.5));stats.probplot(y,dist='norm',plot=ax);ax.set_title('Q–Q график стоимости аренды');save('qq')
 plt.figure(figsize=(7,3.5));plt.scatter(distance/1000,y,s=8,alpha=.32,color=BLUE);xx=np.linspace(distance.min(),distance.max(),300);plt.plot(xx/1000,f(xx),color=ORANGE,label=chosen);plt.xlabel('Расстояние до центра, км');plt.ylabel('Стоимость аренды, руб.');plt.legend();save('regression')
 plt.figure(figsize=(7,3.5));plt.bar(models,[r[5] for r in reg],color=BLUE);plt.xticks(rotation=20,ha='right');plt.ylabel('RMSE по 5 блокам проверки, руб.');save('reg_compare')
 plt.figure(figsize=(7,3.5));plt.boxplot(g,labels=['Косметический','Дизайнерский','Евроремонт']);plt.ylabel('Стоимость аренды, руб.');save('anova')
 plt.figure(figsize=(7,3.5));
 for i,col in enumerate([BLUE,GREEN,ORANGE]):plt.scatter(X[lab==i,2]/1000,y[lab==i],s=9,alpha=.5,color=col,label='Кластер '+str(i+1))
 plt.xlabel('До центра, км');plt.ylabel('Стоимость аренды, руб.');plt.legend();save('clusters')
 plt.figure(figsize=(7,3.2));plt.plot([r[0] for r in kval],[r[2] for r in kval],marker='o',color=BLUE);plt.xlabel('k');plt.ylabel('Silhouette');save('silhouette')
 for name,vals,l,c,u,yl in [('xbar',means,xl,xb,xu,'Средняя аренда, руб.'),('s_chart',sd,sl,sb,su,'СКО, руб.'),('p_chart',pc,pl,p,pu,'Доля вне диапазона')]:
  plt.figure(figsize=(7,3.2));plt.plot(labels_t,vals,marker='o',color=BLUE,label='Наблюдения');plt.axhline(c,color=GREEN,label='CL');plt.axhline(l,color=ORANGE,ls='--',label='LCL/UCL');plt.axhline(u,color=ORANGE,ls='--');plt.ylabel(yl);plt.legend(fontsize=8);save(name)
 fig,ax=plt.subplots(figsize=(7,3.5));ax.bar([r[0] for r in pareto],[r[1] for r in pareto],color=BLUE);ax.set_ylabel('Количество');ax2=ax.twinx();ax2.plot([r[0] for r in pareto],[r[3]*100 for r in pareto],marker='o',color=ORANGE);ax2.set_ylim(0,105);ax2.set_ylabel('Накопленная доля, %');save('pareto')
 plt.figure(figsize=(7,3.5));plt.plot(range(1,7),means,marker='o',color=BLUE,label='Факт');plt.plot(range(1,8),tf(np.arange(1,8,dtype=float)),marker='o',ls='--',color=ORANGE,label=best);plt.xticks(range(1,8),labels_t+['01–02.2026'],rotation=15);plt.ylabel('Средняя аренда, руб.');plt.legend();save('trend')
 plt.figure(figsize=(7,3.2));plt.bar(tm,[r[4] for r in trmodel],color=BLUE);plt.xticks(rotation=20,ha='right');plt.ylabel('RMSE на последних двух периодах, руб.');save('trend_compare')
 plt.figure(figsize=(7,3.5));rc=Counter(r.get('M') for r in valid);plt.barh([str(k) for k,v in rc.most_common()],[v for k,v in rc.most_common()],color=BLUE);plt.xlabel('Частота');save('repair_freq')
 result={'raw':len(rows),'annual':len(annual),'n':n,'desc_header':dh,'desc':desc,'repair':rc,'corr':corr,'pearson':pear,'spearman':spear,'reg':reg,'chosen':chosen,'coef':coef,'forecast':forecast,'anova':anova,'cluster':cluster,'centers':centers,'history':hist,'k_eval':kval,'silhouette':sil,'quality':quality,'period_counts':[len(periods[p]) for p in per],'dynamic':dyn,'trend_models':trmodel,'trend_best':best,'trend_forecast':nextv,'trend_coef':tc,'avg_growth':(means[-1]/means[0])**(1/5)-1,'panel_n':nn}
 (out/'results.json').write_text(json.dumps(clean(result),ensure_ascii=False,indent=2),encoding='utf-8');write_csv(out/'descriptive.csv',[dh,*desc]);write_csv(out/'correlation.csv',[['Признак','Pearson','p','Spearman','p'],*corr]);write_csv(out/'cluster_assignments.csv',[['cluster_id','price','metro','center','rooms','Z_price','Z_metro','Z_center','Z_rooms','d1','d2','d3','cluster'],*[[r['A'],*X[i],*z[i],*dist[i],lab[i]+1] for i,r in enumerate(valid)]]);write_csv(out/'panel.csv',[['boundary',*labels_t],*[[b,*panel[:,i]] for i,b in enumerate(common)]]);write_csv(out/'dynamic.csv',[['Период','n','Среднее','Базисный прирост','Цепной прирост','Базисный темп','Цепной темп','Цепной прирост %'],*dyn]);write_csv(out/'quality.csv',[['Период','n','Xbar','LCL','CL','UCL','S','LCL S','CL S','UCL S','p','LCL p','CL p','UCL p'],*quality['rows']]);print('Готово:',out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--out',default='results');a=p.parse_args();main(a.input,a.out)
