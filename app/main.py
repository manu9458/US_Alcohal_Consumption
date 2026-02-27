import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, render_template, request

# Add src to path for module importing
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_engineering.preprocessor import DataPreprocessor
from src.forecasting.engine import ForecastEngine
from src.causal_impact.analyzer import PolicyAnalyzer
from src.anomaly_detection.detector import AnomalyDetector
from src.clustering.state_segments import StateSegmenter
from src.simulation.scenario import ScenarioSimulator

# --- Path Configurations ---
RAW_DATA_PATH = os.path.join('data', 'rawdata', 'niaaa_apparent_per_capita_consumption_1977_2023.csv')
PROCESSED_DATA_PATH = os.path.join('data', 'processed', 'cleaned_consumption.csv')
MODEL_ARTIFACTS = os.path.join('models')

app = Flask(__name__)

# --- Initialization Data Fetching ---
_cached_df = None
_cached_states = None

def load_all_states():
    global _cached_df, _cached_states
    if _cached_df is None:
        processor = DataPreprocessor(RAW_DATA_PATH, PROCESSED_DATA_PATH)
        _cached_df = processor.run_pipeline()
        _cached_states = ['National'] + sorted([s.title() for s in _cached_df['state'].unique() if s.lower() != 'national'])
    return _cached_df, _cached_states

# Ensure directories exist
os.makedirs(os.path.join('app', 'static', 'css'), exist_ok=True)
os.makedirs(os.path.join('app', 'templates'), exist_ok=True)


@app.route('/')
def overview():
    try:
        df, state_list = load_all_states()
        total_records = len(df)
        min_year = df['year'].min()
        max_year = df['year'].max()
        regions_count = len(df['state'].unique())

        nat_df = df.groupby('year')['ethanol_all_drinks_gallons_per_capita'].mean().reset_index()
        fig = px.line(nat_df, x='year', y='ethanol_all_drinks_gallons_per_capita',
                      labels={'ethanol_all_drinks_gallons_per_capita': 'Mean Gallons Per Capita', 'year': 'Year'},
                      title='National Average Consumption Trend (1977-2023)')
        fig.update_traces(line=dict(color='#58a6ff', width=3))
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#8b949e'))
        fig.update_xaxes(showgrid=True, gridcolor='#30363d')
        fig.update_yaxes(showgrid=True, gridcolor='#30363d')
        plot_html = fig.to_html(full_html=False, include_plotlyjs=False)
        
        # Add a Bubble Chart for State-Level EDA (Most recent year)
        latest_year = df['year'].max()
        recent_df = df[df['year'] == latest_year].copy()
        
        fig2 = px.scatter(recent_df, x='ethanol_all_drinks_gallons_per_capita', y='state', 
                          size='ethanol_all_drinks_gallons_per_capita', color='state',
                          labels={'ethanol_all_drinks_gallons_per_capita': 'Consumption (Gallons per Capita)', 'state': 'State'},
                          title=f'State-Level Consumption EDA Bubble Graph ({latest_year})',
                          height=800)
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#8b949e'), showlegend=False)
        fig2.update_xaxes(showgrid=True, gridcolor='#30363d')
        fig2.update_yaxes(showgrid=True, gridcolor='#30363d')
        bubble_html = fig2.to_html(full_html=False, include_plotlyjs=False)

        table_html = df.head(10).to_html(classes='dataframe', index=False)

        return render_template('index.html', total_records=total_records, min_year=min_year, max_year=max_year,
                               regions_count=regions_count, plot_html=plot_html, bubble_html=bubble_html, table_html=table_html)
    except Exception as e:
        return f"Failed to load dataset: {str(e)}"

@app.route('/forecast', methods=['GET', 'POST'])
def forecast():
    df, state_list = load_all_states()
    if request.method == 'POST':
        state_sel = request.form.get('state', state_list[0])
        horizon = int(request.form.get('horizon', 7))

        try:
            engine = ForecastEngine(data_path=PROCESSED_DATA_PATH, artifact_path=MODEL_ARTIFACTS, target_state=state_sel)
            engine.load_time_series()
            results, best_mod = engine.evaluate_all(test_size=5)
            forecast_df = engine.generate_forecast(horizon_years=horizon)

            historic_ts = engine.ts.reset_index()
            historic_ts.columns = ['ds', 'y']

            fig = go.Figure()

            # History
            fig.add_trace(go.Scatter(x=historic_ts['ds'], y=historic_ts['y'], 
                                     mode='lines+markers', name='Actual Historic', line=dict(color='#8b949e')))
                                     
            # Forecast mean
            forecast_df['ds'] = pd.to_datetime(forecast_df['ds'])
            fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat'], 
                                     mode='lines', name='Forecasted Mean', line=dict(color='#58a6ff', dash='dash')))
                                     
            # Confidence Bands
            fig.add_trace(go.Scatter(x=forecast_df['ds'].tolist() + forecast_df['ds'].tolist()[::-1],
                                     y=forecast_df['yhat_upper'].tolist() + forecast_df['yhat_lower'].tolist()[::-1],
                                     fill='toself', fillcolor='rgba(88, 166, 255, 0.2)', 
                                     line=dict(color='rgba(255,255,255,0)'),
                                     name='95% Confidence Interval'))
            
            fig.update_layout(title=f"Predictive Trajectory for {state_sel} (via {best_mod})",
                              xaxis_title="Year", yaxis_title="Consumption (Gallons per capita)",
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#8b949e'))
            fig.update_xaxes(showgrid=True, gridcolor='#30363d')
            fig.update_yaxes(showgrid=True, gridcolor='#30363d')
            plot_html = fig.to_html(full_html=False, include_plotlyjs=False)

            metrics = results[best_mod]['metrics']
            return render_template('forecast.html', states=state_list, state_sel=state_sel, horizon=horizon,
                                   plot_html=plot_html, best_mod=best_mod, metrics=metrics)
        except Exception as e:
            return render_template('forecast.html', states=state_list, state_sel=state_sel, horizon=horizon, error=str(e))
    else:
        return render_template('forecast.html', states=state_list, state_sel=state_list[0], horizon=7)

@app.route('/policy', methods=['GET', 'POST'])
def policy():
    df, state_list = load_all_states()
    events = {"COVID-19 Pandemic (2020)": 2020, "Financial Crisis (2008)": 2008}
    
    if request.method == 'POST':
        state_sel = request.form.get('state', state_list[0])
        ev_sel = request.form.get('event', list(events.keys())[0])
        event_year = events[ev_sel]
        
        try:
            analyzer = PolicyAnalyzer(PROCESSED_DATA_PATH)
            res = analyzer.run_interrupted_time_series(state_sel.lower(), event_year)
            
            if not res:
                return render_template('policy.html', states=state_list, state_sel=state_sel, events=events, ev_sel=ev_sel, error="Insufficient structural data to execute impact test securely.")
            
            ts = res['data']
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ts['year'], y=ts['consumption'], mode='lines+markers', name='Actual Delivery', line=dict(color='#8b949e')))
            fig.add_trace(go.Scatter(x=ts['year'], y=ts['counterfactual'], mode='lines', 
                                     name='Synthetic Counterfactual',
                                     line=dict(color='#f85149', dash='dash')))
            fig.add_vline(x=event_year, line_width=2, line_dash="dash", line_color="#3fb950", 
                          annotation_text="Intervention Threshold")
                          
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#8b949e'))
            fig.update_xaxes(showgrid=True, gridcolor='#30363d')
            fig.update_yaxes(showgrid=True, gridcolor='#30363d')
            plot_html = fig.to_html(full_html=False, include_plotlyjs=False)
            
            return render_template('policy.html', states=state_list, state_sel=state_sel, events=events, ev_sel=ev_sel,
                                   res=res, has_result=True, plot_html=plot_html)
        except Exception as e:
            return render_template('policy.html', states=state_list, state_sel=state_sel, events=events, ev_sel=ev_sel, error=str(e))
    
    return render_template('policy.html', states=state_list, state_sel=state_list[0], events=events, ev_sel=list(events.keys())[0])

@app.route('/trend', methods=['GET', 'POST'])
def trend():
    df, state_list = load_all_states()
    
    if request.method == 'POST':
        state_sel = request.form.get('state', state_list[0])
        show_z = request.form.get('show_z') == '1'
        show_if = request.form.get('show_if') == '1'
        show_breaks = request.form.get('show_breaks') == '1'
        
        try:
            detector = AnomalyDetector(PROCESSED_DATA_PATH)
            ts = detector.get_state_series(state_sel.lower())
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ts['year'], y=ts['consumption'], mode='lines', name='Actual Base', line=dict(color='#8b949e')))
            
            if show_z:
                z_res = detector.detect_z_score_anomalies(state_sel.lower())
                z_anomalies = z_res[z_res['is_anomaly_z'] == 1]
                fig.add_trace(go.Scatter(x=z_anomalies['year'], y=z_anomalies['consumption'], 
                                         mode='markers', marker=dict(color='#f85149', size=8, symbol='x'), name='Z-Score Alert'))
                                         
            if show_if:
                if_res = detector.detect_isolation_forest(state_sel.lower())
                if_anomalies = if_res[if_res['is_anomaly_if'] == 1]
                fig.add_trace(go.Scatter(x=if_anomalies['year'], y=if_anomalies['consumption'], 
                                         mode='markers', marker=dict(color='#d2a8ff', size=8, symbol='square-open'), name='ISO-Forest Alert'))

            if show_breaks:
                breaks = detector.find_structural_breaks(state_sel.lower())
                for b in breaks:
                    fig.add_vline(x=b, line_width=1.5, line_dash="dot", line_color="#3fb950", annotation_text="Shift Break")
                    
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#8b949e'))
            fig.update_xaxes(showgrid=True, gridcolor='#30363d')
            fig.update_yaxes(showgrid=True, gridcolor='#30363d')
            plot_html = fig.to_html(full_html=False, include_plotlyjs=False)
            
            return render_template('trend.html', states=state_list, state_sel=state_sel,
                                   show_z=show_z, show_if=show_if, show_breaks=show_breaks, plot_html=plot_html)
        except Exception as e:
            # Add basic error handling if needed, omitting for brevity
            pass

    return render_template('trend.html', states=state_list, state_sel=state_list[0], show_z=True, show_if=True, show_breaks=True)

@app.route('/intelligence')
def intelligence():
    try:
        segmenter = StateSegmenter(PROCESSED_DATA_PATH)
        segmenter.engineer_features()
        cluster_df = segmenter.run_clustering(apply_pca=True)
        summary = segmenter.summarize_clusters()
        
        cluster_df_reset = cluster_df.reset_index()
        
        # Convert kmeans_cluster to string for categorical coloring
        cluster_df_reset['kmeans_cluster_str'] = 'Segment ' + cluster_df_reset['kmeans_cluster'].astype(str)
        
        # Bubble Chart showing Growth Rate, Avg Consumption, and Volatility
        fig = px.scatter(cluster_df_reset, 
                         x='avg_consumption', 
                         y='growth_rate', 
                         size='volatility', 
                         color='kmeans_cluster_str', 
                         hover_name='state',
                         hover_data=['trend_slope', 'pca_1', 'pca_2'],
                         labels={
                             'avg_consumption': 'Avg Consumption (Gallons/Capita)',
                             'growth_rate': 'CAGR (Growth Rate)',
                             'kmeans_cluster_str': 'Customer Segment',
                             'volatility': 'Volatility (Bubble Size)'
                         },
                         title='Customer Segment Bubble Graph: Trend (Growth) vs Consumption',
                         size_max=40,
                         color_discrete_sequence=px.colors.qualitative.Pastel)
                         
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#8b949e'))
        fig.update_xaxes(showgrid=True, gridcolor='#30363d')
        fig.update_yaxes(showgrid=True, gridcolor='#30363d')
        plot_html = fig.to_html(full_html=False, include_plotlyjs=False)
        
        summary_html = summary.style.format("{:.3f}").to_html(classes='dataframe')
        detail_html = cluster_df.drop(columns=['pca_1', 'pca_2']).to_html(classes='dataframe')

        return render_template('intelligence.html', plot_html=plot_html, summary_html=summary_html, detail_html=detail_html)
    except Exception as e:
        return f"Error computing intelligence metrics: {str(e)}"

@app.route('/scenario', methods=['GET', 'POST'])
def scenario():
    df, state_list = load_all_states()
    if request.method == 'POST':
        state_sel = request.form.get('state')
        high_mod = float(request.form.get('high_mod', 3.5))
        low_mod = float(request.form.get('low_mod', -2.5))
        
        try:
            forecast_file = os.path.join(MODEL_ARTIFACTS, f"{state_sel.lower()}_forecast_to_2030.csv")
            if not os.path.exists(forecast_file):
                engine = ForecastEngine(data_path=PROCESSED_DATA_PATH, artifact_path=MODEL_ARTIFACTS, target_state=state_sel)
                engine.load_time_series()
                engine.best_model_name = "Prophet"
                engine.generate_forecast(horizon_years=7)
                
            simulator = ScenarioSimulator(forecast_file)
            results = simulator.run_simulation(high_growth_mod=high_mod, low_growth_mod=low_mod)
            
            fig = px.line(results, x='ds', y='yhat_simulated', color='Scenario')
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#8b949e'))
            fig.update_xaxes(showgrid=True, gridcolor='#30363d')
            fig.update_yaxes(showgrid=True, gridcolor='#30363d')
            plot_html = fig.to_html(full_html=False, include_plotlyjs=False)
            
            deltas = simulator.compute_scenario_deltas(results)
            table_html = deltas.style.format({
                "Terminal_Value": "{:.4f}",
                "Abs_Difference_vs_Base": "{:.4f}",
                "Pct_Difference_vs_Base": "{:.2f}%"
            }).to_html(classes='dataframe')

            return render_template('scenario.html', states=state_list, state_sel=state_sel, high_mod=high_mod, low_mod=low_mod,
                                   plot_html=plot_html, table_html=table_html)
        except Exception as e:
            return render_template('scenario.html', states=state_list, state_sel=state_sel, high_mod=high_mod, low_mod=low_mod, error=str(e))

    return render_template('scenario.html', states=state_list, state_sel=state_list[3] if len(state_list) > 3 else state_list[0], high_mod=3.5, low_mod=-2.5)

if __name__ == "__main__":
    app.run(debug=True, port=8501)
