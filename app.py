"""Compare archived electrospinning diameter regressors in Streamlit."""
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from electrospinning_chemistry import build_phys, solvent_props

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


def main():
    st.set_page_config(page_title='Electrospinning diameter predictor', layout='wide')
    st.title('Electrospinning diameter predictor')
    st.write('Compare archived regression models for mean fiber diameter.')
    st.subheader('Model selection')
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
    with st.form('recipe'):
        left, right = st.columns(2)
        with left:
            st.subheader('Formulation')
            p1 = st.selectbox('Primary polymer', ['PCL', 'Gelatin'])
            p2 = st.selectbox('Secondary polymer', ['None', 'PCL', 'Gelatin'])
            share_input = st.slider('Primary polymer mass fraction', 0.0, 1.0, 0.5, 0.01)
            s1 = st.selectbox('Primary solvent', list(solvent_props))
            s2 = st.selectbox('Secondary solvent', ['None'] + list(solvent_props))
            ratio_input = st.slider('Secondary solvent volume fraction', 0.0, 1.0, 0.5, 0.01)
            concentration = st.number_input('Total polymer concentration (% w/v)', min_value=0.01, value=10.0, step=0.5)
        with right:
            st.subheader('Processing conditions')
            voltage = st.number_input('Applied voltage (kV)', min_value=0.01, value=15.0)
            distance = st.number_input('Collector distance (cm)', min_value=0.01, value=15.0)
            flow = st.number_input('Flow rate (mL/h)', min_value=0.001, value=1.0, format='%.3f')
            temperature = st.number_input('Temperature (°C)', min_value=-20.0, max_value=100.0, value=25.0)
            humidity = st.number_input('Relative humidity (%)', min_value=0.0, max_value=100.0, value=45.0)
        submitted = st.form_submit_button('Predict diameter')
    if submitted:
        if p2 == p1 or s2 == s1:
            st.error('Select different primary and secondary components, or choose None.')
        else:
            share = 1.0 if p2 == 'None' else share_input
            ratio = 0.0 if s2 == 'None' else ratio_input
            try:
                x = recipe_features(p1, p2, share, s1, s2, ratio, concentration,
                                    voltage, distance, flow, temperature, humidity)
                st.session_state['last_features'] = x
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
    if not selected:
        st.info('Select at least one model to compare.')
        return
    keys = [tuple(choice.split(' · ')) for choice in selected]
    if 'last_features' in st.session_state:
        x = st.session_state['last_features']
        st.subheader('Predicted diameter')
        predictions = []
        display_choices = list(dict.fromkeys(selected + comparison_choices))
        scores = historical.set_index(['dataset', 'model'])
        for choice in display_choices:
            prediction = max(0.0, float(load_model(choice).predict(x)[0]))
            dataset_name, model_name = choice.split(' · ')
            score = scores.loc[(dataset_name, model_name)]
            predictions.append({'Model': display_name(choice), 'Diameter (nm)': prediction,
                                'CV MAE (nm)': score['CV_MAE'], 'CV RMSE (nm)': score['CV_RMSE'],
                                'CV R²': score['CV_R2']})
        st.metric(display_name(selected[0]), f"{predictions[0]['Diameter (nm)']:.1f} nm")
        table = pd.DataFrame(predictions)
        if mode == 'Automatic' and show_comparison:
            table['Selection'] = ['Selected' if name == display_name(selected[0]) else 'Alternative' for name in table['Model']]
        st.dataframe(table.round(2), hide_index=True)
        if len(table) > 1:
            st.bar_chart(table.set_index('Model')[['Diameter (nm)']])
        if mode == 'Manual comparison' and len(predictions) == 2:
            with st.expander('Optional exploratory weighted prediction'):
                weight = st.slider(f'Weight for {display_name(selected[0])}', 0.0, 1.0, 0.5, 0.01)
                combined = weight * predictions[0]['Diameter (nm)'] + (1-weight) * predictions[1]['Diameter (nm)']
                st.metric('Weighted diameter', f'{combined:.1f} nm')
                st.caption('User-defined weights. No historical validation score is available for this combination.')
        st.caption('Predictions use the last submitted formulation. Single-component selections ignore the corresponding fraction slider.')
        with st.expander('Calculated descriptors'):
            st.dataframe(x.T.rename(columns={0: 'Value'}))
    st.subheader('Historical validation of selected models')
    indexed = historical.set_index(['dataset', 'model'])
    visible_metrics = indexed.loc[keys].reset_index().round(3).rename(columns={'dataset': 'Collection'})
    visible_metrics['model'] = [display_name(f'{collection} · {model}') for collection, model in zip(visible_metrics['Collection'], visible_metrics['model'])]
    visible_metrics['Collection'] = visible_metrics['Collection'].map(COLLECTION_LABELS)
    visible_metrics = visible_metrics[['Collection', 'model', 'CV_R2', 'CV_MAE', 'CV_RMSE',
                                       'Test_R2', 'Test_MAE', 'Test_RMSE']].rename(columns={'model': 'Model'})
    st.dataframe(visible_metrics, hide_index=True)
    st.caption('Archived 80/20 results. The primary collection uses pooled training out-of-fold predictions. The alternative collection uses fixed validation observations from the earlier cohort, with later additions in training. The protocols differ.')
    st.caption('Predictions use the archived 80/20 training models. CV and test metrics are historical and the two CV protocols differ.')
    st.warning('Exploratory predictions. No independent external validation. Chemical compatibility and experimental feasibility are not assessed.')


if __name__ == '__main__':
    main()
