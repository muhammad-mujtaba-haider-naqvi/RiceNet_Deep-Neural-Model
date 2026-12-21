import base64
from html import escape
from io import BytesIO

from PIL import Image, ImageOps
import streamlit as st

from views import inference
from views.research import saved_gradcam
from views.shared import hero, panel


DISCLAIMER = (
    "RiceNet is an academic deep learning research prototype designed to classify four supported rice leaf conditions. "
    "Predictions are model-generated estimates and should not replace professional agricultural assessment."
)
CONDITIONS = {
    "Healthy": ("Healthy tissue", "The model found the image most consistent with its healthy leaf examples. Those leaves typically show green tissue without the visible damage patterns of the other three classes.", None),
    "Brown Spot": ("Fungal disease", "Brown spot typically appears as small circular or oval brown lesions. Older spots may have pale centers and darker margins.", "https://old.celkau.in/Crops/Cereals/Rice/pests.aspx"),
    "Hispa": ("Insect-induced damage", "Rice hispa beetles scrape leaf surfaces, leaving pale streaks along the veins. Larvae feed within the leaf and may leave translucent patches.", "https://agritech.tnau.ac.in/org_farm/orgfarm_agripest_rice.html"),
    "Leaf Blast": ("Fungal disease", "Leaf blast can cause elongated or diamond-shaped lesions with pale centers and darker margins.", "https://apps.lucidcentral.org/pppw_v10/text/web_full/entities/rice_blast_252.htm"),
}
ICONS = {
    "chip": '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m3 18 5-5 4 3 4-6 5 6"/>',
    "chart": '<path d="M4 20h16M6 17v-4m6 4V8m6 9V4"/>',
    "upload": '<path d="M12 16V4m-5 5 5-5 5 5M4 16v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
}
STATE = ("scanner_image", "scanner_filename", "scanner_result", "scanner_error", "scanner_opacity")


def _icon(name):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="#b5fb83" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round">'
        + ICONS[name] + "</svg>"
    )
    return f'<img alt="" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode("ascii")}">'


def _clear():
    for key in STATE:
        st.session_state.pop(key, None)


def _reset():
    _clear()
    st.session_state.scanner_widget = st.session_state.get("scanner_widget", 0) + 1


def _replace(key):
    _clear()
    uploaded = st.session_state.get(key)
    if uploaded is None:
        return
    try:
        st.session_state.scanner_image = inference.decode_image(uploaded.getvalue())
        st.session_state.scanner_filename = uploaded.name
    except inference.ScannerError as exc:
        st.session_state.scanner_error = str(exc)


def _image_url(image, limit=1000):
    preview = ImageOps.contain(image, (limit, limit), Image.Resampling.LANCZOS)
    encoded = BytesIO()
    preview.save(encoded, format="JPEG", quality=90)
    return f"data:image/jpeg;base64,{base64.b64encode(encoded.getvalue()).decode('ascii')}"


@st.cache_data(show_spinner=False)
def _condition_examples(notebook, cell):
    try:
        correct = saved_gradcam(notebook, cell)[0]
        with Image.open(BytesIO(correct)) as figure:
            # Select the four original-image panels in the notebook figure, omitting titles and margins.
            bounds = [(0.021, .055, .286, .248), (.021, .301, .286, .493),
                      (.021, .546, .286, .739), (.021, .792, .286, .986)]
            labels = ("Brown Spot", "Healthy", "Hispa", "Leaf Blast")
            examples = {}
            for label, (left, top, right, bottom) in zip(labels, bounds):
                crop = figure.crop((left * figure.width, top * figure.height, right * figure.width, bottom * figure.height))
                examples[label] = _image_url(crop.convert("RGB"), limit=132)
            return examples
    except (IndexError, KeyError, OSError, ValueError):
        return {}


def _condition_panel(data, labels):
    thumbnails = _condition_examples(data["notebook"], data["gradcam"]["source_cell"])
    rows = []
    for label in sorted(labels, key=lambda value: value != "Healthy"):
        thumbnail = f'<img alt="" src="{thumbnails[label]}">' if label in thumbnails else ""
        rows.append(f'<div class="condition-row">{thumbnail}<span>{escape(label)}</span></div>')
    source = '<p class="example-caption">Example crops from the notebook’s test figures</p>' if thumbnails else ""
    st.html('<section class="conditions"><h2>Supported Conditions</h2>' + "".join(rows) + source + "</section>")


def _feature_panel():
    hero(
        "AI Diagnostic Studio",
        "Rice Leaf<br>Disease Scanner",
        "Upload a rice leaf image and let RiceNet analyze it using advanced deep learning and explainable artificial intelligence.",
    )
    features = [
        ("chip", "AI-Powered Classification", "Identifies four supported rice leaf conditions."),
        ("image", "Grad-CAM Visualization", "Highlights regions that influenced the prediction."),
        ("chart", "Confidence Analysis", "Displays the model’s class-wise prediction scores."),
    ]
    st.html("".join(
        f'<div class="scanner-feature">{_icon(icon)}<div><strong>{title}</strong><small>{detail}</small></div></div>'
        for icon, title, detail in features
    ))


def _uploader(config):
    key = f"scanner_upload_{st.session_state.get('scanner_widget', 0)}"
    st.html(f'<div class="upload-title">{_icon("upload")}<h2>Upload Rice Leaf Image</h2></div>')
    st.file_uploader(
        "Upload rice leaf image",
        type=["jpg", "jpeg", "png"],
        max_upload_size=inference.UPLOAD_LIMIT_MB,
        label_visibility="collapsed",
        key=key,
        on_change=_replace,
        args=(key,),
    )
    st.caption("Drag and drop a JPG, JPEG, or PNG, or select Upload to browse.")
    image = st.session_state.get("scanner_image")
    result = st.session_state.get("scanner_result")
    if image is not None:
        st.caption(f"Ready to analyze · {st.session_state.scanner_filename}")
        primary, secondary = st.columns([1.2, 1], gap="small")
        should_analyze = primary.button(
            "Analyze Image", type="primary", width="stretch", disabled=config is None or result is not None,
        )
        secondary.button("Replace Image", on_click=_reset, width="stretch")
        return should_analyze and result is None and config is not None
    return False


def _show_workflow():
    st.html(
        '<section class="scanner-workflow"><h2>How It Works</h2>'
        f'<div>{_icon("upload")}<p><strong>1. Upload</strong><small>Select a rice leaf image.</small></p></div>'
        f'<div>{_icon("chip")}<p><strong>2. Analyze</strong><small>Run the trained model on your image.</small></p></div>'
        f'<div>{_icon("chart")}<p><strong>3. Results</strong><small>Review confidence scores and Grad-CAM.</small></p></div></section>'
    )


def _report(result, config, image, overlay):
    labels = config["class_names"]
    condition = labels[result.index]
    rows = "".join(
        f"<tr><th scope='row'>{escape(label)}</th><td>{score:.2%}</td></tr>"
        for label, score in zip(labels, result.scores)
    )
    visualization = (
        f'<figure><img alt="Grad-CAM overlay" src="{_image_url(overlay)}"><figcaption>Grad-CAM overlay</figcaption></figure>'
        if overlay is not None else ""
    )
    width, height = config["image_size"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>RiceNet Analysis Report</title>
<style>
body{{margin:auto;max-width:820px;padding:2rem;font:16px/1.55 system-ui;color:#102a22}}
h1,h2{{color:#174f3b}} .tag{{font-weight:700;color:#22664e}}
.images{{display:flex;gap:1rem;flex-wrap:wrap}} figure{{margin:0;flex:1 1 240px}}
img{{width:100%;height:250px;object-fit:contain;background:#edf4ed;border-radius:12px}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}} th,td{{padding:.5rem;border-bottom:1px solid #c9ddd1}}
th{{text-align:left}} td{{text-align:right}} footer{{margin-top:2rem;border-top:2px solid #22664e;padding-top:1rem}}
</style></head><body>
<header><p class="tag">RiceNet</p><h1>Rice Leaf Analysis Report</h1></header>
<p>Analyzed {result.analyzed_at:%Y-%m-%d %H:%M:%S UTC}</p>
<h2>{escape(condition)} · {result.scores[result.index]:.2%} model confidence</h2>
<p>{escape(config["architecture"])} · {width} × {height} RGB · checkpoint epoch {config["best_epoch"]} · {result.inference_ms:,.1f} ms inference</p>
<table><thead><tr><th scope="col">Condition</th><th scope="col">Model score</th></tr></thead><tbody>{rows}</tbody></table>
<div class="images"><figure><img alt="Uploaded rice leaf image" src="{_image_url(image)}"><figcaption>Uploaded image</figcaption></figure>{visualization}</div>
<footer>{escape(DISCLAIMER)}</footer></body></html>"""


def _results(result, config, image):
    labels = config["class_names"]
    condition = labels[result.index]
    kind, description, source = CONDITIONS[condition]
    with st.container(key="panel_scanner_result"):
        panel("Analysis Results", "Prediction from the uploaded image")
        summary, distribution = st.columns([1, 1.1], gap="large")
        with summary:
            status = "healthy" if condition == "Healthy" else "condition"
            st.html(
                f'<div class="scan-outcome {status}"><span>{escape(kind)}</span>'
                f'<h3>{escape(condition)}</h3><strong>{result.scores[result.index]:.2%}</strong><small>Model confidence</small></div>'
            )
            st.markdown(description + (f" [Agricultural reference]({source})" if source else ""))
            st.caption("The confidence score reflects the model’s four-class output. It cannot establish whether a prediction is correct.")
        with distribution:
            st.markdown("**Class scores**")
            rows = []
            for index, (label, score) in enumerate(zip(labels, result.scores)):
                selected = index == result.index
                marker = " · predicted" if selected else ""
                rows.append(
                    f'<div class="class-score{" predicted" if selected else ""}">'
                    f'<div>{escape(label)}{marker}<strong>{score:.2%}</strong></div>'
                    f'<progress aria-label="{escape(label)} score" value="{score}" max="1"></progress></div>'
                )
            st.html("".join(rows))
        width, height = config["image_size"]
        st.caption(f"{config['architecture']} · {width} × {height} RGB · checkpoint epoch {config['best_epoch']} · {result.inference_ms:,.1f} ms inference")
    with st.container(key="panel_scanner_images"):
        panel("Image and Grad-CAM")
        overlay = None
        if result.heatmap is not None:
            opacity = st.slider("Overlay opacity", 0, 100, 40, step=5, format="%d%%", key="scanner_opacity")
            overlay = Image.blend(result.resized_image, result.heatmap, opacity / 100)
            original, heatmap, blend = st.columns(3, gap="medium")
            original.image(ImageOps.pad(image, result.resized_image.size, color="#102820"), caption="Original upload", width="stretch")
            heatmap.image(result.heatmap, caption="Grad-CAM heatmap", width="stretch")
            blend.image(overlay, caption="Overlay on model input", width="stretch")
            st.caption("Grad-CAM highlights regions that contributed to the predicted class. Warmer colors show stronger positive influence. Its spatial resolution cannot establish lesion boundaries or confirm disease.")
        else:
            st.image(ImageOps.contain(image, (480, 480)), caption="Original upload")
            st.info(result.explanation_error or "Grad-CAM is unavailable for this image.")
        download, another, reset = st.columns([1.4, 1.15, .9], gap="small")
        download.download_button(
            "Download Analysis Report", _report(result, config, image, overlay), file_name="ricenet-analysis.html",
            mime="text/html", type="primary", width="stretch", on_click="ignore",
        )
        another.button("Analyze Another Image", on_click=_reset, width="stretch")
        reset.button("Reset Scanner", on_click=_reset, width="stretch")


def render(data):
    notebook_labels = [row["label"] for row in data["dataset"]["classes"]]
    try:
        config = inference.load_config()
        if config["class_names"] != notebook_labels:
            raise inference.ScannerError("The model class order differs from the saved notebook evaluation.")
    except inference.ScannerError as exc:
        config = None
        st.error(str(exc))
    labels = config["class_names"] if config else notebook_labels

    with st.container(key="scanner_stage"):
        left, center, right = st.columns([1.06, 1.67, .96], gap="medium")
        with left:
            with st.container(key="scanner_features"):
                _feature_panel()
        with center:
            with st.container(key="scanner_center"):
                st.html('<div class="scanner_sphere" aria-hidden="true"></div>')
                beam = st.empty()
                with st.container(key="scanner_upload"):
                    should_analyze = _uploader(config)
                    processing = st.empty()
        with right:
            with st.container(key="scanner_conditions"):
                _condition_panel(data, labels)
        _show_workflow()

    image = st.session_state.get("scanner_image")
    if should_analyze:
        beam.html('<div class="scanner_beam" aria-hidden="true"></div>')
        try:
            with processing.container():
                with st.spinner("Analyzing leaf image…", show_time=True):
                    result = inference.analyze(image, config)
            if image is st.session_state.get("scanner_image"):
                st.session_state.scanner_result = result
                st.session_state.pop("scanner_error", None)
        except inference.ScannerError as exc:
            if image is st.session_state.get("scanner_image"):
                st.session_state.scanner_error = str(exc)
        finally:
            beam.empty()
        st.rerun()

    if error := st.session_state.get("scanner_error"):
        st.error(error)
    if result := st.session_state.get("scanner_result"):
        _results(result, config, image)
    elif image is not None:
        with st.container(key="panel_scanner_preview"):
            header, reset = st.columns([1, 1], vertical_alignment="center")
            header.subheader("Upload Preview", anchor=False)
            reset.button("Reset Scanner", on_click=_reset)
            st.image(ImageOps.contain(image, (430, 360)), caption=st.session_state.scanner_filename)
    st.caption(DISCLAIMER + " The model may assign one of its four labels to unrelated images.")
