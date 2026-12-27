import tempfile
import os
from pathlib import Path
import streamlit as st
from src.auth_ui import require_user, sign_out

st.set_page_config(page_title='ThermoFusionFormer', page_icon='🛰️', layout='wide')
user = require_user()

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.analytics import DATA, ROOT, LABELS, METRICS, table
from src.temporal_sampler import analyze_window, score_candidates
from src.model_files import missing_files, missing_onnx_files, NOVELTY, ONNX_SELECTOR
from src.video_processor import read_window, process_video

st.markdown('''<style>
.block-container {padding-top:2.4rem; max-width:1350px; padding-bottom:3rem;}
[data-testid="stSidebar"] {border-right:1px solid #253650;}
[data-testid="stMetric"] {background:#14243b;border:1px solid #2d415b;border-radius:13px;padding:16px;}
[data-testid="stMetricValue"] {color:#77e5f1; font-weight:650;}
[data-testid="stMetricDelta"] {font-size:14px;}
h1,h2,h3 {letter-spacing:-.025em;} .eyebrow {color:#61d4e5;font-size:12px;letter-spacing:.17em;font-weight:700;margin-bottom:9px;}
</style>''',unsafe_allow_html=True)
PAGES = ['Infrared UAV Detection','Temporal Sampling','Research Results','Research Analysis','Architecture','About & Documentation']
DEMO_ONLY = os.getenv('THERMOFUSION_DEMO_ONLY') == '1'
ONNX_MODE = os.getenv('THERMOFUSION_ONNX_MODE') == '1'
active_missing = missing_onnx_files if ONNX_MODE else missing_files
if st.session_state.get('page') not in PAGES:
    st.session_state['page'] = PAGES[0]
with st.sidebar:
    st.markdown('<p class="eyebrow">KIET · RESEARCH PROJECT</p>',unsafe_allow_html=True)
    st.title('ThermoFusionFormer')
    st.caption('Infrared UAV detection · v5')
    page = st.radio('Workspace',PAGES,key='page',label_visibility='collapsed')
    st.divider()
    if DEMO_ONLY: st.info('Hosted research demo')
    elif active_missing(): st.warning('Recorded results mode')
    elif ONNX_MODE: st.success('Live model · optimized CPU inference')
    else: st.success('Checkpoint files present')
    st.caption('Anti-UAV · seed 42 / 43 / 44')
    st.caption('Saved experimental artifacts')
    if user is not None:
        st.divider()
        st.caption('Signed in as')
        st.text(user['name'])
        if st.button('Sign out', width='stretch'):
            sign_out()

@st.cache_data
def load(name): return table(name)

@st.cache_resource
def detector(onnx_mode):
    if onnx_mode:
        from src.onnx_inference import ONNXDetector
        return ONNXDetector()
    from src.inference import Detector
    return Detector()

@st.cache_resource
def selector(onnx_mode):
    if onnx_mode:
        from src.onnx_inference import ExportedSelector
        return ExportedSelector()
    from src.inference import load_selector
    return load_selector()


def chart(fig, **kwargs):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#101d30',plot_bgcolor='#101d30',font_color='#dce8f4',margin=dict(l=25,r=20,t=48,b=30),**kwargs)
    st.plotly_chart(fig,width='stretch')


def heading(title, description):
    st.markdown('<p class="eyebrow">THERMOFUSIONFORMER / V5</p>',unsafe_allow_html=True)
    st.title(title); st.caption(description)


def recorded_demo():
    st.info('Recorded experiment evidence · supplied failure-case figure and seed-42 held-out summary. These are archived research observations.')
    st.image(str(DATA/'fig_failure_cases.png'),caption='Recorded failure-case examples from the v5 notebook')
    st.dataframe(load('all_runs_per_seed.csv').query('variant == "learned_gumbel" and seed == 42'),hide_index=True,width='stretch')


def result_chart(split='test', metric='mAP50'):
    df=load('summary_mean_std.csv').query('split == @split').copy()
    df['Policy']=df.variant.map(LABELS); df['Series']=np.where(df.variant=='learned_gumbel','Proposed','Matched policies')
    df=df.sort_values(metric+'_mean',ascending=True)
    fig=px.bar(df,x=metric+'_mean',y='Policy',color='Series',orientation='h',error_x=metric+'_std',color_discrete_map={'Proposed':'#55dbe5','Matched policies':'#52769e'},labels={metric+'_mean':METRICS[metric]+' (%)'},text_auto='.2f')
    chart(fig,title=f'{split.title()} {METRICS[metric]} · mean ± SD',height=490,showlegend=False)


def temp_upload(upload, suffix):
    path=Path(tempfile.mkdtemp(prefix='thermofusion-'))/('input'+suffix)
    path.write_bytes(upload.getvalue()); return path


def remove_temp(path):
    path.unlink(missing_ok=True); path.parent.rmdir()

if page=='Infrared UAV Detection':
    heading('Infrared UAV Detection','Explore saved detector results and temporal video inference.')
    if DEMO_ONLY:
        st.info('This hosted edition displays verified experiment results. Use Temporal Sampling for interactive video analysis, or run the local checkpoint edition for live detection.')
        mode='Recorded results demonstration'
    else:
        mode=st.radio('Mode',['Live checkpoint inference','Recorded results demonstration'],horizontal=True,index=1 if active_missing() else 0)
    if mode.startswith('Recorded'): recorded_demo()
    else:
        missing=active_missing()
        if missing:
            st.error('Required files: '+', '.join(missing)); recorded_demo()
        else:
            st.selectbox('Model',['ThermoFusionFormer · Learned Gumbel + GapFiLM / seed 42'])
            max_frames=None
            if ONNX_MODE:
                st.info('Live detection uses the verified CPU export of the original trained model. The free instance processes a short segment at a time.')
                max_frames=st.slider('Frames to process from the start of the video',9,60,24)
            col1,col2=st.columns([2,1]); upload=col1.file_uploader('Infrared video',type=['mp4','avi','png','jpg','jpeg']); conf=col2.slider('Confidence threshold',0.05,0.95,0.25,0.05)
            if upload and Path(upload.name).suffix.lower() in {'.jpg','.jpeg','.png'}:
                st.warning('This trained model requires nine sequential frames. Choose a video with at least nine frames. A single-frame checkpoint is unavailable.')
                image=cv2.imdecode(np.frombuffer(upload.getvalue(),np.uint8),cv2.IMREAD_COLOR)
                if image is None: st.error('Invalid image data.')
                else: st.image(image,channels='BGR',width=400)
            elif upload:
                st.video(upload.getvalue())
                if st.button('Run detection',type='primary'):
                    source=temp_upload(upload,Path(upload.name).suffix)
                    output=source.parent/'annotated.mp4'; bar=st.progress(0); status=st.empty(); preview=st.empty()
                    def progress(n,total,frame,row):
                        bar.progress(min(n/max(1,total),1)); status.write(f'Frame {n}/{total or "?"} · '+('Buffering' if row is None else f'Selected positions {(row["offs"]+1).tolist()} · gaps {np.diff(row["offs"]).tolist()}'))
                        if n==1 or n%5==0: preview.image(frame,channels='BGR',width=500)
                    try:
                        with st.spinner('Restoring the model and processing video…'):
                            model=detector(ONNX_MODE); df=process_video(source,output,model,conf,progress,max_frames=max_frames)
                        bar.progress(1); st.success(f'Completed on {model.device} · {len(df.query("status == \'detected\'"))} detection records.'); st.session_state['detection_result']=(output.read_bytes(),df)
                    except Exception as exc: st.error(f'Inference unavailable: {exc}')
                    finally:
                        output.unlink(missing_ok=True); remove_temp(source)
                if 'detection_result' in st.session_state:
                    video,df=st.session_state['detection_result']; st.dataframe(df,width='stretch'); st.download_button('Download annotated MP4',video,'annotated.mp4','video/mp4'); st.download_button('Download detection CSV',df.to_csv(index=False),'detections.csv','text/csv')
elif page=='Temporal Sampling':
    heading('Temporal sampling','Inspect candidate triplets and how motion, contrast and redundancy affect selection.')
    upload=st.file_uploader('Inspect an infrared video window',type=['mp4','avi'])
    start=st.number_input('Window start frame (zero-based)',min_value=0,value=0,step=1,disabled=not bool(upload))
    if upload:
        path=temp_upload(upload,Path(upload.name).suffix)
        try: frames=read_window(path,int(start)); st.caption('User-supplied video · nine-frame window')
        except ValueError as e: st.error(str(e)); st.stop()
        finally: remove_temp(path)
    else:
        frames=[]
        for i in range(9):
            image=np.zeros((100,160),np.uint8)+35; cv2.circle(image,(30+10*i,50),3,220,-1); frames.append(image)
        st.info('Synthetic moving-point example for demonstrating cue computation. Upload video for research footage.')
    policies=['Heuristic (six candidates)','Fixed gap 1','Fixed gap 2','Fixed gap 3','Fixed gap 4','Random gap','Local heuristic (four candidates)']
    if not DEMO_ONLY and (ONNX_SELECTOR if ONNX_MODE else NOVELTY).exists():
        policies.insert(1,'Learned Gumbel')
    policy=st.selectbox('Selection policy',policies)
    rows=analyze_window(frames,local=policy.startswith('Local'))
    coeff=st.columns(3); alpha=coeff[0].slider('Motion coefficient',0.,1.,.55); beta=coeff[1].slider('Contrast coefficient',0.,1.,.35); gamma=coeff[2].slider('Redundancy penalty',0.,1.,.25)
    scores=score_candidates(rows,dict(alpha=alpha,beta=beta,gamma=gamma,local=policy.startswith('Local'))); k=int(scores.argmax()); logits=None
    if policy=='Learned Gumbel':
        try:
            if ONNX_MODE:
                k,logits=selector(ONNX_MODE).select(rows)
            else:
                from src.inference import learned_selection
                k,logits=learned_selection(rows,selector(ONNX_MODE))
            st.success('Trained seed-42 selector restored. Fixed notebook prior used.')
        except Exception as e: st.warning(f'Learned selector unavailable. Showing heuristic selection: {e}')
    elif policy.startswith('Fixed'): k=int(policy[-1])-1
    elif policy=='Random gap': k=int(np.random.RandomState(42).randint(4))
    elif policy.startswith('Local'): k=int(scores[:4].argmax())
    selected=rows[k]['offs']; st.subheader(f'Selected triplet {tuple(map(int, selected+1))} · gaps {tuple(map(int, np.diff(selected)))}')
    for i,col in enumerate(st.columns(9)):
        col.image(frames[i],channels='BGR' if frames[i].ndim == 3 else 'RGB',caption=f'{"✓ " if i in selected else ""}Frame {i+1}',width='stretch')
    matrix=np.array([[1 if i in row['offs'] else 0 for i in range(9)] for row in rows]); matrix[k]*=2
    names=['Gap 1','Gap 2','Gap 3','Gap 4','Asymmetric 1','Asymmetric 2']
    chart(go.Figure(go.Heatmap(z=matrix,x=list(range(1,10)),y=names,colorscale=[[0,'#25334b'],[.5,'#5184a6'],[1,'#4de0b5']],showscale=False,hovertemplate='Candidate %{y} · Frame %{x}<extra></extra>')),height=320,title='Temporal window · selected candidate in green')
    df=pd.DataFrame({'Candidate':names,'Positions':[tuple(map(int, r['offs']+1)) for r in rows],'Motion':[r['mot'] for r in rows],'Contrast':[r['qual'] for r in rows],'Redundancy':[r['red'] for r in rows],'Heuristic score':scores})
    if logits is not None: df['Learned logit']=logits
    st.dataframe(df,hide_index=True,width='stretch')
    st.latex(r'S_k = \alpha M_k + \beta C_k - \gamma R_k')
elif page=='Research Results':
    heading('Research results','ThermoFusionFormer performance, temporal sampling experiments, and seed-level variability.')
    cols=st.columns(2); split=cols[0].radio('Split',['test','val'],horizontal=True); metric=cols[1].selectbox('Metric',list(METRICS),index=3,format_func=lambda m:METRICS[m])
    learned=load('summary_mean_std.csv').query('split == @split and variant == "learned_gumbel"').iloc[0]
    st.subheader('ThermoFusionFormer · '+split.title()+' performance')
    for col, key in zip(st.columns(len(METRICS)),METRICS):
        col.metric(METRICS[key],f'{learned[key+"_mean"]:.2f}%')
    st.caption('Recorded mean scores over three seeds (42, 43, 44).')
    st.subheader('Matched temporal policy evaluation')
    result_chart(split,metric)
    df=load('summary_mean_std.csv').query('split == @split').copy(); df['Policy']=df.variant.map(LABELS); st.dataframe(df[['Policy','n_seeds',*METRICS]],hide_index=True,width='stretch')
    raw=load('all_runs_per_seed.csv').query('split == @split').copy(); raw['Policy']=raw.variant.map(LABELS); chart(px.bar(raw,x='Policy',y=metric,color=raw.seed.astype(str),barmode='group',color_discrete_sequence=['#5dcddd','#5a7dc1','#79e5ae'],labels={metric:METRICS[metric]+' (%)','color':'Seed'}), title='Per-seed comparison')
    st.subheader('Training curves'); a,b=st.columns(2); variant=a.selectbox('Policy',list(LABELS),format_func=LABELS.get); seed=b.selectbox('Seed',[42,43,44]); df=load(f'antiuav_paper__{variant}__s{seed}_results.csv'); metrics=[c for c in df if c.startswith('metrics/')]; chart(px.line(df,x='epoch',y=metrics,title='Validation metrics over epochs')); chart(px.line(df,x='epoch',y=[c for c in df if 'loss' in c]),title='Training and validation losses')
elif page=='Research Analysis':
    heading('Research analysis','Sequence-level uncertainty, stratified performance and recorded selection diagnostics.')
    ci=load('sequence_bootstrap_ci95.csv'); fig=go.Figure(go.Scatter(x=ci.delta_seq_recall_pp,y=ci.variant,mode='markers',marker=dict(color='#56dbe6',size=11),error_x=dict(type='data',symmetric=False,array=ci.ci95_high-ci.delta_seq_recall_pp,arrayminus=ci.delta_seq_recall_pp-ci.ci95_low))); fig.add_vline(x=0,line_dash='dash'); chart(fig,title='Sequence recall difference vs recorded reference · 95% CI',height=430); st.dataframe(ci,hide_index=True)
    part=load('stratified_size_clutter_breakdown.csv'); st.subheader('Stratified recall'); chart(px.imshow(part.set_index('variant'),text_auto='.1f',color_continuous_scale='teal'),height=460)
    st.image(str(DATA/'fig_stratified_breakdown.png'),caption='Saved stratified evaluation'); st.subheader('Temporal selection and cue sensitivity'); st.image(str(DATA/'fig_cue_ablation_and_sensitivity.png'),caption='Saved selection-level coefficient sensitivity and temporal-gap distributions')
    st.dataframe(load('detector_and_selection_ablation.csv'),hide_index=True,width='stretch'); st.caption('Selection distributions are selection-level diagnostics. Detector metrics are available only where reported in the CSV and do not establish individual module effects.')
    st.subheader('Failure cases'); st.image(str(DATA/'fig_failure_cases.png')); st.subheader('Latency'); latency=load('latency_benchmark_v5.csv'); st.info('The supplied v5 latency CSV is empty.') if latency.empty else st.dataframe(latency)
elif page=='Architecture':
    heading('Architecture & methodology','Implementation diagram and equations from the supplied paper and v5 notebook.')
    st.image(str(ROOT/'assets/architecture.png'),caption='Figure 1 · final research paper',width='stretch')
    st.image(str(DATA/'fig3_temporal_patterns_v5.png'),caption='Six temporal patterns')
    st.markdown('### 1. Temporal cues and learned selection'); st.write('Compute downsampled frame motion using top-k dilated differences, local contrast using standard deviation, and pairwise intensity similarity as redundancy. The MLP adds a learned correction to the heuristic prior. At inference, it chooses the maximum logit.'); st.latex(r'\ell_k=\operatorname{MLP}(M_k,C_k,R_k)+0.55M_k+0.35C_k-0.25R_k'); st.markdown('### 2. GapFiLM conditioning'); st.latex(r'd=( (t_2-t_1)/8, (t_3-t_2)/8 )'); st.latex(r'F^\prime=(1+\gamma(d))\odot F+\beta(d)'); st.write('Three selected grayscale frames form the detector input cube. The exact saved model is a YOLOv8-YAML-based triplet detector from the OSFormer fork, with three GapFiLM neck hooks. The newest frame provides the displayed anchor detection.')
else:
    heading('About & documentation','ThermoFusionFormer · KIET Group of Institutions, Ghaziabad, India')
    st.markdown('### Research team\n- Aditya Shukla\n- Abhishek Tripathi\n- Abhishek Singh\n- Abhishek Kumar\n\n**Faculty mentor** Akash Kumar')
    st.download_button('Download research paper',(ROOT/'research/paper.pdf').read_bytes(),'ThermoFusionFormer-paper.pdf','application/pdf'); st.download_button('Download v5 notebook source',(ROOT/'research/notebook_v5.ipynb').read_bytes(),'notebook_v5.ipynb')
    st.markdown('### Dataset\nAnti-UAV RGBT infrared sequences, split by sequence into 160 training, 67 validation and 91 held-out test sequences. Three seeds (42, 43, 44).\n\n### Installation'); st.code('pip install -r requirements.txt\npython -m streamlit run app.py',language='bash'); st.write('See README for checkpoint and pinned fork setup. The research detector requires temporal video.'); st.markdown('[GitHub repository](https://github.com/AbhishekTripathi2005/ThermoFusionFormer)')
