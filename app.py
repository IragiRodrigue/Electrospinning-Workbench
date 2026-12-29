"""Compare archived electrospinning diameter regressors in Streamlit."""
from pathlib import Path
import json
import logging
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from electrospinning_chemistry import build_phys, solvent_props
from fiber_background import background_html
from run_store import RunStore

ART = BASE / 'artifacts'
FEATURES = json.loads((BASE / 'features_24.json').read_text(encoding='utf-8'))
# Public display names. Internal identifiers remain unchanged for archive loading.
NAMES = {'ETR': 'Mirelvune', 'RF': 'Talqevora', 'GB': 'Qirelvano',
         'GB_HUBER': 'Zoruvellan', 'HGB': 'Pelmoriva',
         'ADA': 'Nuvetharo', 'XGB': 'Rilqenova'}
SUFFIXES = {'ETR': 'ETR', 'RF': 'RF', 'GB': 'GB', 'GB_HUBER': 'GB',
            'HGB': 'HGB', 'ADA': 'ADA', 'XGB': 'XGB'}
COLLECTION_LABELS = {'N236': 'Version 1', 'N294': 'Version 2'}
CHOICES = [f'{dataset} · {model}' for dataset in COLLECTION_LABELS for model in NAMES]
DEFAULT = 'N236 · ETR'
LOGGER = logging.getLogger(__name__)


def get_run_store():
    return RunStore()


def record_event(store, event_type, detail=None):
    try:
        store.log_event(event_type, detail)
    except Exception as exc:
        LOGGER.warning('Could not record event (%s)', type(exc).__name__)


def display_name(choice):
    collection, model = choice.split(' · ')
    return f'{NAMES[model]} {COLLECTION_LABELS[collection]} - {SUFFIXES[model]}'


def display_ranking(ranking, dataset):
    visible = ranking[['model', 'CV_MAE', 'CV_RMSE', 'CV_R2']].copy()
    visible['model'] = visible['model'].map(lambda model: display_name(f'{dataset} · {model}'))
    return visible.rename(columns={'model': 'Model'}).reset_index(drop=True)


@st.cache_resource
def load_model(choice):
    dataset, name = choice.split(' · ')
    obj = joblib.load(BASE / 'models' / dataset / f'{name}.joblib')
    model = obj['pipeline'] if isinstance(obj, dict) else obj
    estimator = model.named_steps['model'].regressor_
    if 'n_jobs' in estimator.get_params():
        estimator.set_params(n_jobs=1)
    return model


def select_preset(values):
    st.session_state['selected_models'] = values


def rank_models(historical, dataset, criterion):
    column = {'MAE': 'CV_MAE', 'RMSE': 'CV_RMSE', 'R²': 'CV_R2'}[criterion]
    rows = historical[historical['dataset'] == dataset].copy()
    return rows.sort_values([column, 'model'], ascending=[criterion != 'R²', True])


def recipe_features(p1, p2, share, s1, s2, ratio, concentration, voltage,
                    distance, flow, temperature, humidity):
    volume = 10.0
    mass = concentration * volume / 100
    row = dict(polymer_1_name=p1, polymer_2_name=p2,
               polymer_1_mass_g=mass * share, polymer_2_mass_g=mass * (1-share),
               polymer_total_mass_g=mass, solvent_1_name=s1, solvent_2_name=s2,
               solvent_1_volume_ml=volume * (1-ratio), solvent_2_volume_ml=volume * ratio,
               solvent_total_volume_ml=volume, polymer_total_wv_pct=concentration,
               applied_voltage_kv=voltage, collector_distance_cm=distance,
               flow_rate_ml_h=flow, temperature_c=temperature, humidity_rh_pct=humidity)
    x = build_phys(pd.DataFrame([row]))[FEATURES]
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError('The recipe produced non-finite descriptors.')
    return x


def section_heading(number, title, subtitle):
    st.html(f'<div class="section-heading"><span class="section-number">{number}</span><div><h2>{title}</h2><p>{subtitle}</p></div></div>')


def diameter_chart(table, selected_name):
    chart_data = table[['Model', 'Diameter (nm)']].copy()
    chart_data['Status'] = np.where(chart_data['Model'] == selected_name, 'Selected', 'Comparison')
    chart_data = chart_data.sort_values('Diameter (nm)', ascending=False)
    order = chart_data['Model'].tolist()
    maximum = max(float(chart_data['Diameter (nm)'].max()), 1.0)
    spec = {
        'height': max(110, 42 * len(chart_data)),
        'background': 'transparent',
        'encoding': {
            'y': {'field': 'Model', 'type': 'nominal', 'sort': order,
                  'axis': {'title': None, 'labelLimit': 280, 'labelPadding': 10,
                           'labelColor': '#d7e3f2', 'labelFontSize': 12, 'domain': False, 'ticks': False}},
            'x': {'field': 'Diameter (nm)', 'type': 'quantitative',
                  'scale': {'domain': [0, maximum * 1.22]},
                  'axis': {'title': 'Predicted diameter (nm)', 'titleColor': '#aabbd0',
                           'labelColor': '#aabbd0', 'gridColor': '#26384e', 'domain': False}},
            'tooltip': [{'field': 'Model', 'type': 'nominal'},
                        {'field': 'Diameter (nm)', 'type': 'quantitative', 'format': '.1f'},
                        {'field': 'Status', 'type': 'nominal'}]
        },
        'layer': [
            {'mark': {'type': 'bar', 'cornerRadiusEnd': 6, 'height': 21},
             'encoding': {'color': {'field': 'Status', 'type': 'nominal', 'legend': None,
                                     'scale': {'domain': ['Selected', 'Comparison'],
                                               'range': ['#48d6bc', '#7289d9']}}}},
            {'mark': {'type': 'text', 'align': 'left', 'baseline': 'middle', 'dx': 6,
                      'color': '#e7eef8', 'fontSize': 12},
             'encoding': {'text': {'field': 'Diameter (nm)', 'type': 'quantitative', 'format': '.1f'}}}
        ],
        'config': {'view': {'stroke': None}}
    }
    st.vega_lite_chart(chart_data, spec, width='stretch')


def main():
    st.set_page_config(page_title='Spinning Workbench', layout='wide', page_icon='🔬',
                       initial_sidebar_state='expanded')
    styles = '\n'.join((BASE / name).read_text(encoding='utf-8')
                       for name in ('workbench.css', 'fiber_background.css'))
    st.html('<style>' + styles + '</style>')
    with st.sidebar:
        st.markdown('### Workbench')
        page = st.radio('Navigation', ['Prediction', 'Inverse Design', 'Authors'],
                        label_visibility='collapsed', key='navigation')
        st.divider()
        st.markdown('### Appearance')
        motion = st.toggle('Background animation', value=True)
        intensity = st.slider('Background intensity', 0, 100, 35, disabled=not motion)
    if motion and intensity:
        st.html(background_html(intensity))
    st.html("""
    <div class="workbench-hero">
      <div class="hero-content">
        <div class="hero-eyebrow"><span class="status-dot"></span> MATERIALS RESEARCH · PREDICTION STUDIO</div>
        <h1>Spinning Workbench</h1>
        <div class="hero-tags"><span>Electrospinning</span><span>Fiber diameter</span><span>Model comparison</span></div>
      </div>
    </div>
    """)
    if page == 'Inverse Design':
        inverse_design_page()
    elif page == 'Authors':
        authors_page()
    else:
        prediction_page()


def prediction_page():
    section_heading('01', 'Model selection', 'Choose a version and a selection strategy.')
    store = get_run_store()
    historical = pd.read_csv(ART / 'historical_metrics.csv')
    mode = st.radio('Selection mode', ['Automatic', 'Manual comparison'], horizontal=True)
    comparison_choices = []
    if mode == 'Automatic':
        a, b = st.columns(2)
        dataset = a.selectbox('Model collection', ['N236', 'N294'], format_func=COLLECTION_LABELS.get)
        criterion = b.selectbox('Historical CV criterion', ['MAE', 'RMSE', 'R²'])
        ranking = rank_models(historical, dataset, criterion)
        winner = ranking.iloc[0]['model']
        selected = [f'{dataset} · {winner}']
        st.success(f'Selected model: {display_name(selected[0])}')
        st.caption('Selection uses the best historical CV score within the chosen dataset. Lower MAE/RMSE and higher R² are better. Test scores are excluded from selection.')
        show_comparison = st.checkbox('Compare predictions from all seven models', value=True)
        if show_comparison:
            comparison_choices = [f'{dataset} · {name}' for name in ranking['model']]
        with st.expander('Ranking of all seven models'):
            st.dataframe(display_ranking(ranking, dataset), hide_index=True)
    else:
        a, b, c = st.columns(3)
        a.button('All primary models', on_click=select_preset, args=([v for v in CHOICES if v.startswith('N236')],))
        b.button('All alternative models', on_click=select_preset, args=([v for v in CHOICES if v.startswith('N294')],))
        c.button('Compare Mirelvune versions', on_click=select_preset, args=(['N236 · ETR', 'N294 · ETR'],))
        if 'selected_models' not in st.session_state:
            st.session_state['selected_models'] = [DEFAULT]
        selected = st.multiselect('Models to compare', CHOICES, key='selected_models',
                                  format_func=display_name)
    section_heading('02', 'Experiment settings', 'Enter the formulation and electrospinning conditions.')
    with st.form('recipe'):
        left, right = st.columns(2, gap='large')
        with left:
            st.markdown('#### Formulation')
            p1 = st.selectbox('Primary polymer', ['PCL', 'Gelatin'])
            p2 = st.selectbox('Secondary polymer', ['None', 'PCL', 'Gelatin'])
            share_input = st.slider('Primary polymer mass fraction', 0.0, 1.0, 0.5, 0.01)
            s1 = st.selectbox('Primary solvent', list(solvent_props))
            s2 = st.selectbox('Secondary solvent', ['None'] + list(solvent_props))
            ratio_input = st.slider('Secondary solvent volume fraction', 0.0, 1.0, 0.5, 0.01)
            concentration = st.number_input('Total polymer concentration (% w/v)', min_value=0.01, value=10.0, step=0.5)
        with right:
            st.markdown('#### Processing conditions')
            voltage = st.number_input('Applied voltage (kV)', min_value=0.01, value=15.0)
            distance = st.number_input('Collector distance (cm)', min_value=0.01, value=15.0)
            flow = st.number_input('Flow rate (mL/h)', min_value=0.001, value=1.0, format='%.3f')
            temperature = st.number_input('Temperature (°C)', min_value=-20.0, max_value=100.0, value=25.0)
            humidity = st.number_input('Relative humidity (%)', min_value=0.0, max_value=100.0, value=45.0)
        submitted = st.form_submit_button('Predict diameter', type='primary', width='stretch')
    if submitted:
        if p2 == p1 or s2 == s1:
            st.error('Select different primary and secondary components, or choose None.')
            record_event(store, 'validation_failed', {'reason': 'duplicate_component'})
            return
        else:
            share = 1.0 if p2 == 'None' else share_input
            ratio = 0.0 if s2 == 'None' else ratio_input
            try:
                x = recipe_features(p1, p2, share, s1, s2, ratio, concentration,
                                    voltage, distance, flow, temperature, humidity)
                st.session_state['last_features'] = x
                st.session_state['last_recipe'] = {
                    'polymer_1': p1, 'polymer_2': p2, 'primary_mass_fraction': share,
                    'solvent_1': s1, 'solvent_2': s2, 'secondary_volume_fraction': ratio,
                    'concentration_pct_wv': concentration, 'voltage_kv': voltage,
                    'distance_cm': distance, 'flow_ml_h': flow,
                    'temperature_c': temperature, 'humidity_rh_pct': humidity,
                }
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
                record_event(store, 'validation_failed', {'reason': type(exc).__name__})
                return
    if not selected:
        st.info('Select at least one model to compare.')
        return
    keys = [tuple(choice.split(' · ')) for choice in selected]
    if 'last_features' in st.session_state:
        x = st.session_state['last_features']
        section_heading('03', 'Prediction results', 'Diameter estimates for the submitted experiment.')
        predictions = []
        display_choices = list(dict.fromkeys(selected + comparison_choices))
        scores = historical.set_index(['dataset', 'model'])
        for choice in display_choices:
            try:
                prediction = max(0.0, float(load_model(choice).predict(x)[0]))
            except Exception as exc:
                if submitted:
                    record_event(store, 'prediction_failed', {'error_type': type(exc).__name__})
                LOGGER.warning('Prediction failed (%s)', type(exc).__name__)
                st.error('A model could not complete the prediction. Please check the app logs.')
                return
            dataset_name, model_name = choice.split(' · ')
            score = scores.loc[(dataset_name, model_name)]
            predictions.append({'Model': display_name(choice), 'Diameter (nm)': prediction,
                                'CV MAE (nm)': score['CV_MAE'], 'CV RMSE (nm)': score['CV_RMSE'],
                                'CV R²': score['CV_R2']})
        with st.container(border=True):
            st.caption('Selected prediction')
            st.metric(display_name(selected[0]), f"{predictions[0]['Diameter (nm)']:.1f} nm")
        table = pd.DataFrame(predictions)
        if submitted:
            payload = {
                'recipe': st.session_state['last_recipe'],
                'descriptors': {k: float(v) for k, v in x.iloc[0].items()},
                'selection_mode': mode,
                'selection_criterion': criterion if mode == 'Automatic' else None,
                'selected_model': display_name(selected[0]),
                'predictions': table.to_dict(orient='records'),
            }
            try:
                run_id = store.save_run(payload)
                st.caption(f'Run saved · {run_id}')
            except Exception as exc:
                LOGGER.warning('Could not save prediction (%s)', type(exc).__name__)
                st.warning('Prediction completed, but the run could not be saved. Check the database connection.')
        if mode == 'Automatic' and show_comparison:
            table['Selection'] = ['Selected' if name == display_name(selected[0]) else 'Alternative' for name in table['Model']]
        if len(table) > 1:
            st.markdown('#### Diameter comparison')
            st.caption('Teal indicates the selected model.')
            diameter_chart(table, display_name(selected[0]))
        with st.expander('Prediction details', expanded=True):
            st.dataframe(table.round(2), hide_index=True)
        if mode == 'Manual comparison' and len(predictions) == 2:
            with st.expander('Optional exploratory weighted prediction'):
                weight = st.slider(f'Weight for {display_name(selected[0])}', 0.0, 1.0, 0.5, 0.01)
                combined = weight * predictions[0]['Diameter (nm)'] + (1-weight) * predictions[1]['Diameter (nm)']
                st.metric('Weighted diameter', f'{combined:.1f} nm')
                st.caption('User-defined weights. No historical validation score is available for this combination.')
        st.caption('Predictions use the last submitted formulation. Single-component selections ignore the corresponding fraction slider.')
        with st.expander('Calculated descriptors'):
            st.dataframe(x.T.rename(columns={0: 'Value'}))
    section_heading('04', 'Model validation', 'Historical cross-validation and test performance.')
    indexed = historical.set_index(['dataset', 'model'])
    visible_metrics = indexed.loc[keys].reset_index().round(3).rename(columns={'dataset': 'Collection'})
    visible_metrics['model'] = [display_name(f'{collection} · {model}') for collection, model in zip(visible_metrics['Collection'], visible_metrics['model'])]
    visible_metrics['Collection'] = visible_metrics['Collection'].map(COLLECTION_LABELS)
    visible_metrics = visible_metrics[['Collection', 'model', 'CV_R2', 'CV_MAE', 'CV_RMSE',
                                       'Test_R2', 'Test_MAE', 'Test_RMSE']].rename(columns={'model': 'Model'})
    st.dataframe(visible_metrics, hide_index=True)
    st.warning('Exploratory predictions. No independent external validation. Chemical compatibility and experimental feasibility are not assessed.')


def inverse_design_page():
    section_heading('01', 'Inverse design', 'Search processing settings for a target fiber diameter.')
    store = get_run_store()
    with st.form('inverse_design'):
        model_choice = st.selectbox('Prediction model', CHOICES, format_func=display_name)
        target = st.number_input('Target diameter (nm)', min_value=1.0, value=500.0)
        st.markdown('#### Fixed formulation')
        a, b = st.columns(2)
        p1 = a.selectbox('Primary polymer', ['PCL', 'Gelatin'])
        p2 = a.selectbox('Secondary polymer', ['None', 'PCL', 'Gelatin'])
        share = a.slider('Primary polymer mass fraction', 0.0, 1.0, 0.5)
        s1 = b.selectbox('Primary solvent', list(solvent_props))
        s2 = b.selectbox('Secondary solvent', ['None'] + list(solvent_props))
        ratio = b.slider('Secondary solvent volume fraction', 0.0, 1.0, 0.5)
        st.markdown('#### Search bounds')
        a, b = st.columns(2)
        concentration = a.slider('Concentration (% w/v)', 0.1, 40.0, (5.0, 15.0))
        voltage = a.slider('Voltage (kV)', 0.1, 50.0, (10.0, 25.0))
        distance = b.slider('Collector distance (cm)', 0.1, 50.0, (10.0, 20.0))
        flow = b.slider('Flow rate (mL/h)', 0.01, 10.0, (0.5, 2.0))
        a, b = st.columns(2)
        temperature = a.number_input('Temperature (°C)', value=25.0)
        humidity = b.number_input('Relative humidity (%)', min_value=0.0, max_value=100.0, value=45.0)
        count = st.slider('Candidate settings', 20, 500, 100, 20)
        submitted = st.form_submit_button('Search candidates', type='primary', width='stretch')
    if not submitted:
        return
    if p1 == p2 or s1 == s2:
        st.error('Select different primary and secondary components, or choose None.')
        return
    share = 1.0 if p2 == 'None' else share
    ratio = 0.0 if s2 == 'None' else ratio
    rng = np.random.default_rng(42)
    bounds = [concentration, voltage, distance, flow]
    samples = rng.uniform([v[0] for v in bounds], [v[1] for v in bounds], size=(count, 4))
    try:
        with st.spinner('Evaluating candidates…'):
            features = pd.concat([
                recipe_features(p1, p2, share, s1, s2, ratio, c, v, d, f, temperature, humidity)
                for c, v, d, f in samples
            ], ignore_index=True)
            values = np.maximum(0, load_model(model_choice).predict(features))
        results = pd.DataFrame(samples, columns=['Concentration (% w/v)', 'Voltage (kV)',
                                                'Distance (cm)', 'Flow (mL/h)'])
        results['Predicted diameter (nm)'] = values
        results['Target deviation (nm)'] = np.abs(values - target)
        results = results.sort_values('Target deviation (nm)').head(10).reset_index(drop=True)
        st.metric('Closest predicted diameter', f"{results.iloc[0]['Predicted diameter (nm)']:.1f} nm")
        st.dataframe(results.round(3), hide_index=True)
        try:
            store.save_run({'type': 'inverse_design', 'model': display_name(model_choice),
                            'target_nm': target, 'formulation': {'polymer_1': p1, 'polymer_2': p2,
                            'primary_mass_fraction': share, 'solvent_1': s1, 'solvent_2': s2,
                            'secondary_volume_fraction': ratio, 'temperature_c': temperature,
                            'humidity_rh_pct': humidity}, 'bounds': bounds, 'candidate_count': count,
                            'results': results.to_dict(orient='records')})
        except Exception as exc:
            LOGGER.warning('Could not save inverse design (%s)', type(exc).__name__)
            st.warning('Search completed, but the run could not be saved.')
    except Exception as exc:
        LOGGER.warning('Inverse design failed (%s)', type(exc).__name__)
        record_event(store, 'inverse_design_failed', {'error_type': type(exc).__name__})
        st.error('The candidate search could not be completed.')
    st.caption('Candidates require experimental and chemical compatibility checks.')


def authors_page():
    section_heading('01', 'Authors', 'Research team and affiliations.')
    st.markdown('**Iragi Rodrigue Maheshe**  \nDepartment of Bionanotechnology and Bioconvergence Engineering, Graduate School, Jeonbuk National University, Republic of Korea')
    st.markdown('**Kyoungin Kang**  \nDepartment of Bionanotechnology and Bioconvergence Engineering, Graduate School, Jeonbuk National University, Jeonju, Republic of Korea')
    st.markdown('**Chan Hee Park**  \nDepartment of Mechanical Design Engineering, Graduate School, Jeonbuk National University, Jeonju, Republic of Korea')
    st.markdown('Corresponding author [biochan@jbnu.ac.kr](mailto:biochan@jbnu.ac.kr)')


if __name__ == '__main__':
    main()
