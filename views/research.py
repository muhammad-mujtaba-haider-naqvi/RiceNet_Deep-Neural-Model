import base64
from html import escape
import json

import plotly.graph_objects as go
import streamlit as st

from views.shared import MINT, ROOT, TEAL, hero, metrics, panel, plot, provenance


def pipeline(steps):
    items = [
        f"<li><strong>{escape(title)}</strong><small>{escape(detail)}</small></li>"
        for title, detail in steps
    ]
    st.html(f'<ol class="pipeline">{"".join(items)}</ol>')


def overview(data):
    selected = data["model"]
    test = data["test"]
    method, model = st.columns([1.15, 1])
    with method:
        with st.container(key="panel_pipeline"):
            panel("Research pipeline")
            st.markdown(
                "RiceNet studies whether a pretrained vision model can distinguish four rice leaf conditions "
                "using a dataset split that keeps known near-duplicate groups together."
            )
            pipeline([
                ("Prepare", "Verify image records and split groups"),
                ("Preprocess", "Build a 384 px RGB cache"),
                ("Train", "Freeze, then fine-tune ImageNet backbones"),
                ("Compare", "Evaluate variants on validation images"),
                ("Evaluate", "Lock the checkpoint and score the test set"),
            ])
            provenance(data["notebook"], "cells 2–8 and 37–46")
    with model:
        with st.container(key="panel_selected"):
            panel("Selected ConvNeXt-Tiny")
            st.markdown(
                f"The **{selected['image_size'][0]} × {selected['image_size'][1]}** seed-{selected['seed']} run reached "
                f"**{selected['validation_accuracy']:.2%} validation accuracy** at fine-tuning epoch "
                f"**{selected['best_epoch']}**. Its held-out test accuracy was **{test['accuracy']:.2%}** "
                f"across {test['total']} images."
            )
            pipeline([
                ("Transfer learning", "ImageNet weights"),
                ("Fine-tuning", "Full backbone"),
                ("Inference", "Single model, original view"),
            ])
            provenance(data["notebook"], "cells 37–45")


def dataset(data):
    source = data["dataset"]
    rows = source["classes"]
    splits = [("Train", "train", "#54a884"), ("Validation", "validation", TEAL), ("Test", "test", MINT)]
    total = sum(row["total"] for row in rows)
    counts = [sum(row[key] for row in rows) for _, key, _ in splits]
    distribution, split = st.columns([1.25, 1])
    with distribution:
        with st.container(key="panel_classes"):
            panel("Class distribution", f"{total:,} unique images · encoded class order shown")
            fig = go.Figure()
            for label, key, color in splits:
                fig.add_bar(
                    x=[row["label"] for row in rows], y=[row[key] for row in rows],
                    name=label, marker_color=color,
                    hovertemplate=f"{label}: %{{y:,}} images<extra>%{{x}}</extra>",
                )
            fig.update_layout(barmode="stack", yaxis_title="Images")
            plot(fig, height=300, key="dataset_distribution")
            st.dataframe(
                [{label: row[key] for label, key, _ in splits} | {"Class": row["label"], "Total": row["total"]} for row in rows],
                column_order=["Class", "Train", "Validation", "Test", "Total"],
                hide_index=True,
                width="stretch",
            )
    with split:
        with st.container(key="panel_splits"):
            panel("Dataset split")
            fig = go.Figure(go.Pie(
                labels=[label for label, _, _ in splits], values=counts, sort=False, hole=.68,
                marker_colors=[color for _, _, color in splits], textinfo="none", showlegend=False,
                hovertemplate="%{label}<br>%{value:,} images · %{percent}<extra></extra>",
            ))
            fig.add_annotation(text=f"{total:,}<br>images", x=.5, y=.5, showarrow=False, font=dict(size=19, color=MINT))
            plot(fig, height=200, key="dataset_split")
            for (label, _, _), count in zip(splits, counts):
                st.markdown(f"**{label}** · {count:,} images ({count / total:.2%})")
            st.caption("The supplied notebook recovers the cleaned dataset. Dataset provenance, original counts, and the number removed remain unverified. The Grad-CAM section includes saved test examples.")
    provenance(data["notebook"], f"cells {source['source_cell']} and {source['audit_cell']}")


def preparation(data):
    with st.container(key="panel_preprocess"):
        panel("Image preprocessing")
        pipeline([
            ("Decode", "Correct EXIF orientation and convert to RGB"),
            ("Verify", "Match image dimensions and RGB bytes against the saved SHA-256"),
            ("Cache", "Lanczos resize to 384 × 384 and store as uint8"),
            ("Resize", "Antialiased resize to 224 × 224 or 320 × 320"),
            ("Normalize", "ConvNeXt applies its own input normalization"),
        ])
        st.markdown(
            "Training shuffles image indices, then applies random horizontal and vertical flips and random rotation "
            "(Keras factor 0.2). Validation and test use the same resize with augmentation layers in inference mode. "
            "DenseNet121 uses explicit 1/255 rescaling and ImageNet channel normalization."
        )
        provenance(data["notebook"], "cells 3–8, 22 and 31")
    with st.container(key="panel_leakage"):
        panel("Leakage prevention")
        st.markdown(
            "The notebook verifies unique exact-image hashes, checks that each known near-duplicate group is confined to one split, "
            "and matches the locked split hash before evaluation. The test split shares zero exact hashes with the training "
            "and validation splits. These checks reduce the risk of evaluating on images the model effectively saw during training. "
            "The audit leaves teammate exposure unverified."
        )
        provenance(data["notebook"], "cells 2, 42 and 43")


def experiments(data):
    validation_size = sum(row["validation"] for row in data["dataset"]["classes"])
    with st.container(key="panel_trials"):
        panel("Experiment comparison", f"Validation accuracy on the same {validation_size}-image split.")
        category = st.radio("Configurations", ["Training runs", "TTA and ensembles", "All"], horizontal=True)
        rows = data["experiments"]
        if category == "Training runs":
            rows = [row for row in rows if row["category"] == "Training run"]
        elif category == "TTA and ensembles":
            rows = [row for row in rows if row["category"] != "Training run"]
        rows = sorted(rows, key=lambda row: row["validation_accuracy"])
        fig = go.Figure(go.Bar(
            y=[row["name"].replace(" | ", "<br>") for row in rows],
            x=[row["validation_accuracy"] for row in rows],
            orientation="h",
            marker_color=[MINT if row.get("selected") else "#3b9e85" for row in rows],
            text=[f"{row['validation_accuracy']:.2f}%" for row in rows],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:.2f}% validation accuracy<extra></extra>",
        ))
        fig.update_xaxes(range=[0, 100], ticksuffix="%")
        plot(fig, height=max(320, len(rows) * 39 + 36), key="trial_comparison")
        st.dataframe(
            [
                {
                    "Configuration": row["name"].replace(" | ", " · "),
                    "Type": row["category"],
                    "Validation accuracy": f"{row['validation_accuracy']:.2f}%",
                    "Validation macro F1": f"{row['macro_f1']:.2f}%" if row.get("macro_f1") is not None else None,
                    "Checkpoint": row.get("best_epoch"),
                    "Notebook cell": row["source"],
                }
                for row in reversed(rows)
            ],
            hide_index=True,
            width="stretch",
        )
    with st.container(key="panel_trial_detail"):
        panel("Experiment details")
        labels = {row["name"].replace(" | ", " · "): row for row in rows}
        name = st.selectbox("Configuration", list(reversed(labels)))
        row = labels[name]
        st.markdown(row["detail"])
        if row["category"] == "Training run":
            st.markdown(
                f"**{row['size']} × {row['size']}** input · **batch {row['batch']}** · **seed {row['seed']}** · "
                f"**Adam {row['learning_rate']:g}** · sparse categorical cross-entropy"
            )
            st.markdown(
                f"Best epoch **{row['best_epoch']}** · training accuracy **{row['train_accuracy']:.2%}** · "
                f"**{row['epochs_completed']}** completed epochs of **{row['epoch_limit']}** configured"
            )
            if row["patience"]:
                st.caption(f"Early-stopping patience · {row['patience']} epochs")
        evidence = f"cell {row['source']}"
        if row.get("macro_f1_source"):
            evidence += f" · macro F1 in cell {row['macro_f1_source']}"
        provenance(data["notebook"], evidence)


def optimization(data):
    with st.container(key="panel_evolution"):
        panel("ConvNeXt model evolution", "Validation accuracy at four milestones in notebook order.")
        by_cell = {row["source"]: row for row in data["experiments"]}
        stages = ["Frozen baseline", "Full fine-tune", "320 px run", "224 px · seed 7"]
        accuracies = [by_cell[cell]["validation_accuracy"] for cell in (10, 14, 24, 40)]
        fig = go.Figure(go.Scatter(
            x=stages,
            y=accuracies,
            mode="lines+markers",
            line=dict(color=TEAL, width=2),
            marker=dict(color=["#58b5a0"] * 3 + [MINT], size=[8, 8, 8, 13]),
            hovertemplate="%{x}<br>%{y:.2f}% validation accuracy<extra></extra>",
        ))
        fig.update_yaxes(range=[55, 94], ticksuffix="%")
        plot(fig, height=245, key="model_evolution")
        gain = accuracies[-1] - accuracies[0]
        st.caption(f"The selected checkpoint improved on the frozen baseline by {gain:.2f} percentage points.")
        provenance(data["notebook"], "cells 10, 14, 24 and 40")
    with st.container(key="panel_optimization"):
        panel("Optimization findings")
        st.markdown(
            "- **Fine-tuning.** Unfreezing the seed-42 ConvNeXt backbone increased validation accuracy "
            "from 61.72% to 86.35%. The two-stage strategy was retained.\n"
            "- **Class weighting.** Hispa validation recall improved from 71.93% to 80.70%, while overall validation accuracy "
            "fell from 86.35% to 83.09%. The selected run used unweighted training.\n"
            "- **Progressive resolution.** The 320 px run reached 86.65%, a 0.30-point improvement over the original "
            "224 px fine-tune. The independent 224 px seed-7 run later reached 88.13%.\n"
            "- **Test-time augmentation.** Four-view averaging reduced validation accuracy by about 1.19 points at both resolutions. "
            "The selected model uses the original view.\n"
            "- **Ensembling.** The strongest tested ensemble reached 87.54% validation accuracy. The single seed-7 checkpoint "
            "reached 88.13% and was selected for final testing."
        )
        provenance(data["notebook"], "cells 21, 26, 29, 35, 36 and 41–42")


def architecture(data):
    model = data["model"]
    with st.container(key="panel_architecture"):
        panel("ConvNeXt-Tiny architecture", f"{model['parameters']:,} parameters · {model['experiment']}")
        pipeline([
            ("Input", "224 × 224 × 3 RGB"),
            ("Normalize", "ConvNeXt preprocessing"),
            ("Stage 1", "56 × 56 × 96 · 3 blocks"),
            ("Stage 2", "28 × 28 × 192 · 3 blocks"),
            ("Stage 3", "14 × 14 × 384 · 9 blocks"),
            ("Stage 4", "7 × 7 × 768 · 3 blocks"),
            ("Classify", "Global average pooling, then dense softmax"),
        ])
        st.markdown("**Encoded output order** · " + " · ".join(row["label"] for row in data["dataset"]["classes"]))
        st.markdown(
            "The frozen stage trains the classification head on top of ImageNet features. "
            "Full fine-tuning then updates feature and head weights on the rice dataset at Adam 0.0001. "
            "The final four-way softmax uses float32."
        )
        provenance(data["notebook"], "cells 8, 37, 42, 44 and 47 · stage sizes from the checkpoint's serialized configuration")


@st.cache_data(show_spinner=False)
def saved_gradcam(filename, cell):
    saved = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    return [
        base64.b64decode(output["data"]["image/png"])
        for output in saved["cells"][cell - 1]["outputs"]
        if "image/png" in output.get("data", {})
    ]


def explainability(data):
    with st.container(key="panel_gradcam"):
        panel("Grad-CAM")
        st.markdown(
            "Grad-CAM uses gradients from the predicted class logit to weight the ConvNeXt backbone’s final "
            "**7 × 7 × 768** feature maps. The resulting heatmap highlights spatial regions that positively influenced the "
            "prediction. Its coarse spatial resolution limits interpretation of precise lesion boundaries."
        )
        selection = st.radio(
            "Saved notebook examples", ["Hidden", "Correct predictions", "Incorrect predictions"], horizontal=True,
        )
        if selection != "Hidden":
            try:
                correct, incorrect = saved_gradcam(data["notebook"], data["gradcam"]["source_cell"])
            except (OSError, ValueError, KeyError, IndexError):
                st.warning("The saved Grad-CAM examples could not be read from the notebook.")
            else:
                example = correct if selection == "Correct predictions" else incorrect
                st.image(example, caption=f"{selection} · test input, Grad-CAM heatmap, and overlay", width="stretch")
        provenance(data["notebook"], "cells 47–48")


def limitations(data):
    with st.container(key="panel_limits"):
        panel("Contributions and limitations")
        st.markdown(
            "The study verifies a grouped split, compares transfer-learning and inference variants on one validation set, "
            "locks the selected checkpoint, and pairs final test results with Grad-CAM examples."
        )
        st.markdown(
            "- The test evaluation is an internal holdout of 339 images. Performance on independent field datasets remains open.\n"
            "- Healthy images account for 1,488 of 3,355 cleaned images. Hispa has the lowest test F1 at 74.07%.\n"
            "- The original dataset metadata and raw split files were unavailable for an independent audit. "
            "The notebook records zero exact overlap and successful isolation of known near-duplicate groups.\n"
            "- Useful follow-up work would verify source provenance, evaluate independent field images, and measure performance across acquisition conditions."
        )
        provenance(data["notebook"], "cells 2, 41–46 and 48")


def render(data):
    hero(
        "RiceNet research",
        "Research &amp; <em>Innovation</em>",
        "RiceNet: An Optimized Deep Learning Framework for Automated Rice Leaf Disease Classification",
    )
    metrics([
        ("Unique images", f"{sum(row['total'] for row in data['dataset']['classes']):,}", "Cleaned dataset"),
        ("Classes", str(len(data["dataset"]["classes"])), "Rice leaf conditions"),
        ("Validation accuracy", f"{data['model']['validation_accuracy']:.2%}", "Selected checkpoint"),
        ("Test accuracy", f"{data['test']['accuracy']:.2%}", "Internal held-out split"),
    ])
    sections = {
        "Overview": overview, "Dataset": dataset, "Preprocessing": preparation, "Experiments": experiments,
        "Optimization": optimization, "Final model": architecture, "Grad-CAM": explainability, "Limitations": limitations,
    }
    for tab, section in zip(st.tabs(list(sections)), sections.values()):
        with tab:
            section(data)
