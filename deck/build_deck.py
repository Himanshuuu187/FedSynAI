import json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
D=json.load(open('../site/data.json')); A=D['main']['agg']
TEAL=RGBColor(0x0F,0x76,0x6E); INK=RGBColor(0x14,0x1E,0x2B); GR=RGBColor(0x5B,0x67,0x75)
f1=lambda k:A[k]['f1']['m']
# charts
labs=[('E1','Central'),('E2','FedAvg\nIID'),('E3a','FedAvg\nskewed'),('E3b','FedProx'),('E5a','Client\naug.'),('E5b','Server\ncalib.'),('E5c','FedSynAI\n(final)'),('E6','+SecAgg'),('E4-eps8','DP-SGD\nε=8'),('FULL','Full stack\nε≈8')]
cols=['#2a9d5c','#2563d6','#b36b00','#b36b00','#2a9d5c','#2a9d5c','#0f766e','#0f766e','#8b4fd0','#0f766e']
fig,ax=plt.subplots(figsize=(10,4.2),dpi=150)
v=[f1(k) for k,_ in labs]; ax.bar([l for _,l in labs],v,color=cols)
for i,x in enumerate(v): ax.text(i,x+.01,f'{x:.3f}',ha='center',fontsize=9)
ax.set_ylim(.4,.75); ax.set_ylabel('F1 (high earners)'); ax.spines[['top','right']].set_visible(False)
plt.xticks(fontsize=8); plt.tight_layout(); plt.savefig('c_f1.png'); plt.close()
al=D['alpha']; fig,ax=plt.subplots(figsize=(6,3.8),dpi=150)
x=[a['alpha'] for a in al]
ax.plot(x,[a['FedAvg']['f1'] for a in al],'o-',color='#b36b00',label='FedAvg')
ax.plot(x,[a['FedSynAI']['f1'] for a in al],'o-',color='#0f766e',label='FedSynAI')
ax.set_xlabel('Dirichlet α (left = more skew)'); ax.set_ylabel('F1'); ax.legend(); ax.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('c_alpha.png'); plt.close()
mia=D['privacy']['mia']; fig,ax=plt.subplots(figsize=(6,3.8),dpi=150)
ax.barh([m['model'].replace(' (one client, 60 epochs)','') for m in mia],[m['auc'] for m in mia],color='#8b4fd0')
ax.axvline(.5,color='gray',ls='--'); ax.set_xlim(.45,.62); ax.set_xlabel('Membership-inference AUC (0.5 = no leak)')
ax.spines[['top','right']].set_visible(False); plt.tight_layout(); plt.savefig('c_mia.png'); plt.close()

P=Presentation(); P.slide_width=Inches(13.333); P.slide_height=Inches(7.5); blank=P.slide_layouts[6]
def tb(s,x,y,w,h,text,size=18,bold=False,color=INK):
    t=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame; t.word_wrap=True
    lines=text if isinstance(text,list) else [text]
    for i,l in enumerate(lines):
        p=t.paragraphs[0] if i==0 else t.add_paragraph(); p.text=l; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=color; p.space_after=Pt(8)
def slide(title,sub=None):
    s=P.slides.add_slide(blank); b=s.shapes.add_shape(1,0,0,Inches(.25),P.slide_height); b.fill.solid(); b.fill.fore_color.rgb=TEAL; b.line.fill.background()
    tb(s,.7,.35,12,.9,title,32,True)
    if sub: tb(s,.7,1.15,12,.5,sub,16,False,GR)
    tb(s,.7,7.0,12,.4,'FedSynAI · BAI506 · Himanshu Jaiswal (1TD24AI074) · BMSIT&M',11,False,GR); return s
s=P.slides.add_slide(blank); b=s.shapes.add_shape(1,0,0,P.slide_width,P.slide_height); b.fill.solid(); b.fill.fore_color.rgb=TEAL; b.line.fill.background()
tb(s,.9,2.2,11.5,1.5,'FedSynAI',60,True,RGBColor(255,255,255))
tb(s,.9,3.5,11.5,1.2,'A Privacy-Preserving Collaborative AI Framework Using Federated Learning and Generative Synthetic Data',24,False,RGBColor(255,255,255))
tb(s,.9,5.6,11.5,1,['Himanshu Jaiswal · 1TD24AI074 · B.Tech AI&ML','BMS Institute of Technology & Management (VTU) · Mini Project BAI506'],16,False,RGBColor(255,255,255))
s=slide('Problem','Organisations cannot pool sensitive data, yet each holds a biased slice of it')
tb(s,.7,1.9,12,5,['• Privacy law and trust stop hospitals, banks and firms from sharing raw records.','• Federated learning (FL) keeps data local, but skewed (non-IID) clients make the global model forget the minority class: F1 falls from 0.679 to 0.578.','• Shared updates can still leak: membership inference and gradient inversion are real attacks.','• Goal: one framework that keeps accuracy, repairs skew with synthetic data, and measures its own privacy.'],20)
s=slide('Approach','Four layers on top of FedAvg')
tb(s,.7,1.9,12,5,['1. Federated conditional VAE: clients jointly train a generator; no raw rows leave a client.','2. Server synthetic calibration: after each round the server fine-tunes the global model on a class-balanced synthetic pool.','3. Secure aggregation: X25519 pairwise masks, the server learns only the sum of updates.','4. Differential privacy: DP-SGD per client with ε calibrated by the Opacus RDP accountant.','Plus: attack lab (MIA, gradient inversion), fairness audit, robust aggregation, FastAPI deployment, web simulator.'],20)
s=slide('Architecture and stack')
tb(s,.7,1.6,12,5,['Clients (simulated, Dirichlet label-skew partitions) → masked, DP-noised updates → server aggregates (FedAvg / median / trimmed mean) → synthetic calibration → global model → FastAPI /predict (Docker, CI).','Stack: Python, PyTorch (torch.func per-sample gradients), Flower (real gRPC server + 4 client processes), Opacus accountant, MLflow, Streamlit, FastAPI, pytest (14 tests).','Datasets: Adult income (finance), Credit default (banking), Pima Diabetes (healthcare).','Experiments E1 to E6 plus DP, FULL stack, α-sweep, scaling (4/8/12 clients), poisoning defence.'],19)
s=slide('Main result: F1 for high earners','Adult, 4 clients, α=0.3, mean over 2 seeds'); s.shapes.add_picture('c_f1.png',Inches(1.3),Inches(1.8),width=Inches(10.7))
s=slide('What FedSynAI buys','Accuracy stays near the ceiling; minority-class F1 recovers')
tb(s,.7,1.9,12,5,[f"• Centralized: acc {A['E1']['accuracy']['m']:.3f}, F1 {f1('E1'):.3f}, AUC {A['E1']['auc']['m']:.3f}",f"• FedAvg skewed: acc {A['E3a']['accuracy']['m']:.3f}, F1 {f1('E3a'):.3f}",f"• FedSynAI: acc {A['E5c']['accuracy']['m']:.3f}, F1 {f1('E5c'):.3f}, AUC {A['E5c']['auc']['m']:.3f}  (+{f1('E5c')-f1('E3a'):.3f} F1)",f"• FedSynAI + secure aggregation: F1 {f1('E6'):.3f} at +49% communication",'• Accuracy ceiling for this MLP is about 0.85; gradient boosting reaches 0.867.'],22)
s=slide('Heterogeneity sweep'); s.shapes.add_picture('c_alpha.png',Inches(.7),Inches(1.5),width=Inches(7.2))
tb(s,8.2,2,4.7,4.5,['Gains are largest at α 0.3 to 0.5.','At α=0.1 some clients hold almost no positives; both methods fail (F1 ≈ 0).','With 12 clients FedSynAI is ahead of FedAvg, but gain depends on how skew falls.'],18)
s=slide('Privacy and attacks'); s.shapes.add_picture('c_mia.png',Inches(.7),Inches(1.5),width=Inches(7.2))
tb(s,8.2,2,4.7,4.8,['Local-only overfit model leaks (MIA AUC 0.59); federated models sit at chance.','DP-SGD at ε=8 costs little accuracy (0.838) but keeps F1 low (0.583).','Gradient inversion: exact for a single record; defeated by secure aggregation plus DP noise.','Synthetic data: fidelity 0.85, train-on-synthetic AUC 0.89, distance-based MIA 0.50.'],17)
s=slide('Datasets, fairness, robustness')
tb(s,.7,1.7,12,5.2,['• Three datasets. Full DP stack works on Adult (F1 0.659) but fails on small Credit and Diabetes (few hundred rows per client): reported honestly.','• Fairness: federated training does not remove bias present in the data (gender parity gap 0.12 to 0.19).','• Poisoning: 2 sign-flip clients drop FedAvg to 0.78 accuracy; median and trimmed mean restore 0.85. Robust rules cannot be combined with secure aggregation.'],20)
s=slide('Deployment and live demo')
tb(s,.7,1.7,12,5,['• Web simulator: animated FL network, toggles for each layer, secure-aggregation demo, attack lab, in-browser prediction from the exported model.','• FastAPI service: /health, /model-info, /predict, /predict/batch; Dockerfile, docker-compose, GitHub Actions CI.','• Deployed model: test acc 0.841, AUC 0.896.','• Real Flower run (4 client processes, IID): acc 0.842.'],20)
s=slide('Limitations and future work')
tb(s,.7,1.7,12,5.2,['• Clients are simulated on one machine; no multi-host deployment.','• Secure aggregation has no dropout recovery.','• Generator is a federated VAE, not CTAB-GAN+; DP and full-stack runs use one seed.','• Docker/CI written but not executed in this environment.','Future: dropout-tolerant secure aggregation, federated GAN, multi-site pilot, multi-seed DP, personalised FL.'],20)
s=slide('Conclusion')
tb(s,.7,1.9,12,5,['FedSynAI recovers most of the F1 lost to client skew (0.578 → 0.664 against 0.682 centralized) while supporting secure aggregation and differential privacy, with attacks, fairness and deployment evaluated in the same framework.','Thank you. Questions?'],24)
P.save('FedSynAI_Final_Presentation.pptx')
