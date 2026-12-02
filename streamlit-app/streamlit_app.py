"""Run with: streamlit run streamlit_app.py"""
from pathlib import Path
import base64
import hashlib
import html

import streamlit as st

from inference import load_image_upload, load_model_upload


ROOT = Path(__file__).resolve().parent
SHARED_ASSETS = ROOT.parent / 'assets'
st.set_page_config(page_title='SUTD AI · Image classifier', page_icon=str(SHARED_ASSETS / 'sutd-ai-logo.png'), layout='wide')
font = base64.b64encode((ROOT / 'assets/fonts/PressStart2P-Regular.ttf').read_bytes()).decode()
art = base64.b64encode((SHARED_ASSETS / 'background_camera.png').read_bytes()).decode()
logo = base64.b64encode((SHARED_ASSETS / 'sutd-ai-logo.png').read_bytes()).decode()
st.markdown('''
<style>
@font-face {font-family:Pixel;src:url(data:font/ttf;base64,FONT_DATA) format('truetype');font-display:swap;}
.stApp {background:#F5F0E5;color:#183C4A;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1080px;padding-top:3rem;padding-bottom:3rem;}
.workshop-header {display:flex;align-items:center;justify-content:space-between;gap:24px;margin:0 0 28px;}
.workshop-brand {display:flex;align-items:center;gap:20px;}
.workshop-header h1 {font-family:Pixel,monospace;font-size:28px;line-height:1.65;color:#183C4A;padding:0;}
.workshop-header .club-logo {width:88px;height:88px;flex-shrink:0;object-fit:contain;}
.workshop-header .header-art {width:340px;max-width:35%;height:auto;}
[data-testid="stFileUploader"] section {border:2px solid #183C4A;border-radius:0;background:#F5F0E5;}
[data-testid="stFileUploader"] label p {font-family:Pixel,monospace;font-size:13px;line-height:1.6;}
.stButton button, [data-testid="stFileUploader"] button {border:2px solid #183C4A;border-radius:0;box-shadow:3px 3px 0 #183C4A;}
.stButton button[kind="primary"] {background:#183C4A;color:#F5F0E5;}
.prediction-title {font-family:Pixel,monospace;font-size:21px;line-height:1.7;margin-bottom:28px;}
.prediction-row {margin-bottom:24px;}
.prediction-label {display:flex;justify-content:space-between;gap:16px;margin-bottom:10px;font-size:20px;}
.prediction-value {font-family:Pixel,monospace;font-size:14px;align-self:center;}
.prediction-track {height:14px;border:2px solid #183C4A;background:#F5F0E5;}
.prediction-fill {height:100%;background:#6F8164;}
.prediction-row:first-of-type .prediction-fill {background:#C65A3A;}
@media(max-width:640px) {.workshop-header h1{font-size:18px}.workshop-brand{gap:12px}.workshop-header .club-logo{width:64px;height:64px}.workshop-header .header-art{display:none}.block-container{padding-top:2rem}.prediction-title{font-size:18px}}
</style>
'''.replace('FONT_DATA', font), unsafe_allow_html=True)
st.markdown(f'<div class="workshop-header"><div class="workshop-brand">'
            f'<img class="club-logo" src="data:image/png;base64,{logo}" alt="SUTD AI Interest Group">'
            f'<h1>IMAGE<br>CLASSIFIER</h1></div>'
            f'<img class="header-art" src="data:image/png;base64,{art}" alt=""></div>', unsafe_allow_html=True)

left, right = st.columns(2, gap='large')
with left:
    weights_file = st.file_uploader('Model weights', type=['pt', 'h5'], key='weights_upload')
with right:
    image_file = st.file_uploader('Image', type=['png', 'jpg', 'jpeg', 'webp'], key='image_upload', max_upload_size=10)

model = image = None
model_key = image_key = None
with left:
    if weights_file is None:
        st.session_state.pop('loaded_model', None)
    else:
        contents = weights_file.getvalue()
        model_key = hashlib.sha256(contents).hexdigest() + Path(weights_file.name).suffix.lower()
        entry = st.session_state.get('loaded_model', {})
        if entry.get('key') != model_key:
            # Discard the old model before trying a replacement; never infer with stale weights.
            entry = {'key': model_key, 'model': None, 'error': None}
            st.session_state['loaded_model'] = entry
            try:
                with st.spinner('Loading weights…'):
                    entry['model'] = load_model_upload(contents, weights_file.name)
            except Exception as error:
                entry['error'] = (str(error)[:240] if isinstance(error, ValueError) else
                                  'Unable to load this file. Use model.export_model() in the workshop notebook.')
        model = entry['model']
        if entry['error']:
            st.error(entry['error'])
        else:
            st.success(f'{type(model).__name__} loaded')

with right:
    if image_file is not None:
        image_bytes = image_file.getvalue()
        image_key = hashlib.sha256(image_bytes).hexdigest()
        try:
            image = load_image_upload(image_bytes)
        except Exception as error:
            st.error(str(error)[:240] if isinstance(error, ValueError) else 'Unable to read this image.')

result_key = (model_key, image_key)
if st.session_state.get('result_key') != result_key or model is None or image is None:
    st.session_state.pop('predictions', None)
    st.session_state['result_key'] = result_key

if st.button('Predict', type='primary', disabled=model is None or image is None):
    try:
        with st.spinner('Predicting…'):
            st.session_state['predictions'] = model.predict_image(image, top_k=3)
    except (ValueError, RuntimeError):
        st.session_state.pop('predictions', None)
        st.error('Prediction failed. Check the trained model and try another image.')

if image is not None:
    st.divider()
    preview, results = st.columns([1, 1], gap='large')
    with preview:
        st.image(image, width='stretch')
    with results:
        predictions = st.session_state.get('predictions')
        if predictions is not None:
            rows = []
            for name, probability in predictions.itertuples(index=False, name=None):
                percent = probability * 100
                rows.append(f'<div class="prediction-row"><div class="prediction-label">'
                            f'<span>{html.escape(name.capitalize())}</span>'
                            f'<span class="prediction-value">{percent:.1f}%</span></div>'
                            f'<div class="prediction-track" role="progressbar" aria-label="{html.escape(name)}" '
                            f'aria-valuenow="{percent:.1f}" aria-valuemin="0" aria-valuemax="100">'
                            f'<div class="prediction-fill" style="width:{percent:.4f}%"></div></div></div>')
            st.markdown('<div class="prediction-title">Prediction</div>' + ''.join(rows), unsafe_allow_html=True)
