import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import joblib

st.set_page_config(page_title='Pipeline Monitor', page_icon='⚙️', layout='wide', initial_sidebar_state='collapsed')

st.markdown("""
<style>
    .stApp { background: #0a0e17; color: #e0e6ed; }
    [data-testid="stSidebar"] { background: #111827; }
    [data-testid="stHeader"] { background: transparent; }
    
    .hero { text-align: center; padding: 20px 0 10px; }
    .hero-title {
        font-size: 2.4rem; font-weight: 900;
        background: linear-gradient(135deg, #667eea, #43e97b);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-sub { color: #6b7c93; font-size: 0.95rem; margin-top: 5px; }
    
    .tech-tag {
        display: inline-block; background: rgba(102,126,234,0.1);
        color: #98aaff; padding: 4px 14px; border-radius: 20px;
        margin: 3px; font-size: 0.78rem; font-weight: 600;
        border: 1px solid rgba(102,126,234,0.2);
    }
    
    .section-head {
        font-size: 1.2rem; font-weight: 700; color: #c4d0ff;
        margin: 15px 0 10px; padding-bottom: 6px;
        border-bottom: 2px solid rgba(102,126,234,0.15);
    }
    
    .status-healthy {
        background: rgba(46,204,113,0.08); border: 1px solid rgba(46,204,113,0.25);
        border-radius: 12px; padding: 12px 18px; text-align: center;
        color: #6ee7b7; font-weight: 700; font-size: 1.1rem;
    }
    .status-degraded {
        background: rgba(231,76,60,0.08); border: 1px solid rgba(231,76,60,0.25);
        border-radius: 12px; padding: 12px 18px; text-align: center;
        color: #ff6b6b; font-weight: 700; font-size: 1.1rem;
    }
    
    .pipeline-step {
        background: #141b2d; border-radius: 12px; padding: 16px;
        text-align: center; border-top: 3px solid; margin: 5px 0;
    }
    .pipeline-step h4 { color: #e0e6ed; margin: 6px 0 4px; font-size: 0.9rem; }
    .pipeline-step p { color: #7a8ba5; font-size: 0.78rem; margin: 0; }
    .step-num { font-size: 1.5rem; font-weight: 900; }
    
    .footer {
        text-align: center; color: #4a5568; font-size: 0.78rem;
        padding: 12px; margin-top: 25px;
        border-top: 1px solid rgba(255,255,255,0.04);
    }
    .footer a { color: #667eea; text-decoration: none; }
    .footer b { color: #98aaff; }
    
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #141b2d, #1a2235);
        border: 1px solid rgba(255,255,255,0.04);
        border-radius: 14px; padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] { color: #7a8ba5 !important; }
    [data-testid="stMetricValue"] { color: #e8ecf1 !important; font-weight: 800 !important; }
</style>
""", unsafe_allow_html=True)

PLOT_BG = "rgba(0,0,0,0)"
GRID = "rgba(255,255,255,0.05)"
FONT = "#8899aa"

# ---- Header ----
st.markdown("""
<div class="hero">
    <div class="hero-title">⚙️ Automated Data Pipeline</div>
    <div class="hero-sub">Stock Prediction Pipeline with ML Monitoring & Alerting</div>
</div>
""", unsafe_allow_html=True)

techs = ['Prefect', 'Python', 'Scikit-learn', 'Plotly', 'Streamlit', 'ChromaDB']
st.markdown('<div style="text-align:center;">' + ''.join([f'<span class="tech-tag">{t}</span>' for t in techs]) + '</div>', unsafe_allow_html=True)

# ---- Pipeline Architecture ----
st.markdown("---")
st.markdown('<div class="section-head">Pipeline Architecture</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
steps = [
    ("01", "Ingest", "Pull stock data for 5 tickers", "#667eea"),
    ("02", "Transform", "Calculate 14 technical indicators", "#a78bfa"),
    ("03", "Train", "RandomForest model training", "#4facfe"),
    ("04", "Monitor", "Data drift + performance check", "#f093fb"),
    ("05", "Alert", "Flag degradation automatically", "#43e97b"),
]
for col, (num, title, desc, color) in zip([c1,c2,c3,c4,c5], steps):
    with col:
        st.markdown(f"""
        <div class="pipeline-step" style="border-top-color: {color};">
            <div class="step-num" style="color: {color};">{num}</div>
            <h4>{title}</h4>
            <p>{desc}</p>
        </div>
        """, unsafe_allow_html=True)

# ---- System Status ----
st.markdown("---")
st.markdown('<div class="section-head">System Status</div>', unsafe_allow_html=True)

# Load monitoring data
monitor_file = 'data/processed/monitoring_history.json'
metrics_file = 'data/processed/metrics_history.json'
alerts_file = 'data/processed/alerts_history.json'

status = "HEALTHY"
latest_metrics = {}
if os.path.exists(monitor_file):
    with open(monitor_file) as f:
        monitors = json.load(f)
    if monitors:
        latest = monitors[-1]
        status = latest.get('status', 'UNKNOWN')

if os.path.exists(metrics_file):
    with open(metrics_file) as f:
        all_metrics = json.load(f)
    if all_metrics:
        latest_metrics = all_metrics[-1]

total_alerts = 0
if os.path.exists(alerts_file):
    with open(alerts_file) as f:
        all_alerts = json.load(f)
    total_alerts = sum(a.get('total_alerts', 0) for a in all_alerts)

# Status + Metrics
sc1, sc2, sc3, sc4, sc5 = st.columns(5)

with sc1:
    if status == "HEALTHY":
        st.markdown('<div class="status-healthy">✅ HEALTHY</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-degraded">⚠️ DEGRADED</div>', unsafe_allow_html=True)

sc2.metric("Accuracy", f"{latest_metrics.get('accuracy', 'N/A')}")
sc3.metric("ROC-AUC", f"{latest_metrics.get('roc_auc', 'N/A')}")
sc4.metric("Training Runs", f"{len(all_metrics) if os.path.exists(metrics_file) else 0}")
sc5.metric("Total Alerts", f"{total_alerts}")

# ---- Stock Data Charts ----
st.markdown("---")
st.markdown('<div class="section-head">Stock Data Overview</div>', unsafe_allow_html=True)

if os.path.exists('data/processed/stocks_features.csv'):
    df = pd.read_csv('data/processed/stocks_features.csv')
    
    cl, cr = st.columns(2)
    
    with cl:
        st.markdown("##### Price Trends")
        fig_price = go.Figure()
        for symbol in df['symbol'].unique():
            sdf = df[df['symbol'] == symbol]
            fig_price.add_trace(go.Scatter(
                x=sdf['date'], y=sdf['close'],
                name=symbol, mode='lines', line=dict(width=2)
            ))
        fig_price.update_layout(
            plot_bgcolor=PLOT_BG, paper_bgcolor=PLOT_BG,
            font=dict(color=FONT), height=400,
            xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID, title='Price ($)'),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=FONT))
        )
        st.plotly_chart(fig_price, use_container_width=True)
    
    with cr:
        st.markdown("##### RSI by Stock")
        fig_rsi = go.Figure()
        for symbol in df['symbol'].unique():
            sdf = df[df['symbol'] == symbol]
            fig_rsi.add_trace(go.Scatter(
                x=sdf['date'], y=sdf['rsi'],
                name=symbol, mode='lines', line=dict(width=2)
            ))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ff6b6b", annotation_text="Overbought")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#6ee7b7", annotation_text="Oversold")
        fig_rsi.update_layout(
            plot_bgcolor=PLOT_BG, paper_bgcolor=PLOT_BG,
            font=dict(color=FONT), height=400,
            xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID, title='RSI'),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=FONT))
        )
        st.plotly_chart(fig_rsi, use_container_width=True)

# ---- Feature Importance ----
st.markdown("---")
cl2, cr2 = st.columns(2)

with cl2:
    st.markdown('<div class="section-head">Feature Importance</div>', unsafe_allow_html=True)
    if os.path.exists('data/processed/feature_importance.csv'):
        imp = pd.read_csv('data/processed/feature_importance.csv')
        imp = imp.sort_values('importance', ascending=True)
        fig_imp = px.bar(imp, x='importance', y='feature', orientation='h',
                         color='importance', color_continuous_scale='Viridis')
        fig_imp.update_layout(
            plot_bgcolor=PLOT_BG, paper_bgcolor=PLOT_BG,
            font=dict(color=FONT), height=400,
            coloraxis_showscale=False,
            xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

with cr2:
    st.markdown('<div class="section-head">Volatility Comparison</div>', unsafe_allow_html=True)
    if os.path.exists('data/processed/stocks_features.csv'):
        vol = df.groupby('symbol')['volatility_20'].mean().sort_values(ascending=True).reset_index()
        fig_vol = px.bar(vol, x='volatility_20', y='symbol', orientation='h',
                         color='volatility_20', color_continuous_scale='RdYlGn_r',
                         labels={'volatility_20': 'Avg Volatility', 'symbol': 'Stock'})
        fig_vol.update_layout(
            plot_bgcolor=PLOT_BG, paper_bgcolor=PLOT_BG,
            font=dict(color=FONT), height=400,
            coloraxis_showscale=False,
            xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID)
        )
        st.plotly_chart(fig_vol, use_container_width=True)

# ---- Pipeline Run History ----
st.markdown("---")
st.markdown('<div class="section-head">Pipeline Run History</div>', unsafe_allow_html=True)

if os.path.exists(metrics_file):
    m_df = pd.DataFrame(all_metrics)
    m_df['run'] = range(1, len(m_df) + 1)
    
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(
        x=m_df['run'], y=m_df['accuracy'],
        name='Accuracy', mode='lines+markers',
        line=dict(color='#667eea', width=3)
    ))
    fig_hist.add_trace(go.Scatter(
        x=m_df['run'], y=m_df['roc_auc'],
        name='ROC-AUC', mode='lines+markers',
        line=dict(color='#43e97b', width=3)
    ))
    fig_hist.update_layout(
        plot_bgcolor=PLOT_BG, paper_bgcolor=PLOT_BG,
        font=dict(color=FONT), height=350,
        xaxis=dict(title='Pipeline Run', gridcolor=GRID),
        yaxis=dict(title='Score', gridcolor=GRID, range=[0, 1.05]),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=FONT))
    )
    st.plotly_chart(fig_hist, use_container_width=True)

# ---- Run Pipeline Button ----
st.markdown("---")
st.markdown('<div class="section-head">Run Pipeline</div>', unsafe_allow_html=True)

if st.button("▶️ Run Full Pipeline Now", type="primary", use_container_width=True):
    with st.spinner("Running: Ingest → Transform → Train → Monitor → Alert..."):
        import subprocess
        result = subprocess.run(
            ['python', '-m', 'src.pipeline'],
            capture_output=True, text=True, cwd=os.getcwd()
        )
        if result.returncode == 0:
            st.success("✅ Pipeline completed successfully! Refresh to see updated metrics.")
        else:
            st.error(f"Pipeline failed:\n{result.stderr[-500:]}")
    st.rerun()

# Footer
st.markdown("""
<div class="footer">
    Built by <b>Giriraj Kudupudi</b> | Pipeline: Prefect + Scikit-learn + Plotly |
    <a href="https://github.com/GirirajKudupudi">GitHub</a>
</div>
""", unsafe_allow_html=True)