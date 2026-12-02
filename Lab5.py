import time
import streamlit as st
import torch
import pandas as pd
from torchvision import models
from PIL import Image, ImageOps, UnidentifiedImageError

# 1. Page configuration
st.set_page_config(page_title='ResNet18 Image Classifier', layout='wide')
DEVICE = torch.device('cpu')

# 2. Load pretrained model and recommended preprocessing
@st.cache_resource(show_spinner=False)
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights).to(DEVICE)
    model.eval()
    return model, weights.transforms(), weights.meta['categories']

# 3. Preprocess and classify image
@torch.inference_mode()
def classify_image(image, model, preprocess, labels):
    batch = preprocess(image).unsqueeze(0).to(DEVICE)
    start = time.perf_counter()
    logits = model(batch)
    probabilities = torch.softmax(logits[0], dim=0)
    scores, indices = torch.topk(probabilities, 5)
    elapsed = time.perf_counter() - start
    results = pd.DataFrame({
        'Rank': range(1, 6),
        'Class': [labels[i] for i in indices.tolist()],
        'Probability (%)': [p * 100 for p in scores.tolist()]
    })
    return results, tuple(batch.shape), elapsed

# 4. User interface
st.title('Image Classification with ResNet18')
st.write('Upload an image to identify its five most likely ImageNet classes.')
with st.sidebar:
    st.header('Model information')
    st.write('Model: ResNet18')
    st.write('Device: CPU')
    st.write('Dataset: ImageNet (1,000 classes)')
    st.write('Input: 224 × 224 RGB image')
    st.caption('Pretrained model; no additional training is required.')

uploaded = st.file_uploader('Upload a JPG or PNG image', type=['jpg', 'jpeg', 'png'])
if uploaded is None:
    st.info('Please upload an image to start classification.')
    st.stop()

try:
    with Image.open(uploaded) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
    st.error('Invalid or unsupported image. Please upload another image.')
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader('Uploaded image')
    st.image(image, use_container_width=True)
    st.caption(f'Original size: {image.width} × {image.height} pixels')

try:
    with st.spinner('Loading model and classifying image...'):
        model, preprocess, labels = load_model()
        results, shape, elapsed = classify_image(image, model, preprocess, labels)
except (OSError, RuntimeError) as exc:
    st.error(f'Classification failed. Check model download and available memory. {exc}')
    st.stop()

with right:
    st.subheader('Classification result')
    best = results.iloc[0]
    st.metric(str(best['Class']), f"{best['Probability (%)']:.2f}%")
    st.caption(f'Inference and scoring time: {elapsed:.4f} seconds (excluding model loading and preprocessing)')
    st.dataframe(results.round({'Probability (%)': 2}), hide_index=True, use_container_width=True)

st.subheader('Top-5 prediction probabilities')
st.bar_chart(results, x='Class', y='Probability (%)', horizontal=True)
st.caption('The five probabilities may not sum to 100% because other ImageNet classes are omitted.')
st.download_button('Download prediction results (CSV)', results.to_csv(index=False), 'predictions.csv', 'text/csv')
with st.expander('Classification process and complexity'):
    st.write('RGB image → Resize → Center crop → Tensor → Normalize → ResNet18 → Softmax → Top-5')
    st.write(f'Input tensor shape (N, C, H, W): {shape}')
    st.write('Output: 1,000 class scores. ResNet18 uses residual blocks to extract visual features.')
    st.write(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    st.write('This is image-level classification, not object detection. The model predicts one class distribution for the entire image.')
    st.caption('Probabilities are model confidence scores, not guaranteed accuracy. Objects outside ImageNet may be misclassified.')
