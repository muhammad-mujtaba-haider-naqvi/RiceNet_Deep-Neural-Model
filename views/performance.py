from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from views.shared import MINT, TEAL, hero, metrics, panel, plot, provenance


def learning_curves(stages, best_epoch, notebook):
    with st.container(key="panel_curves"):
        panel("Learning curves", "Training and validation history for the selected seed-7 run.")
        stage_control, metric_control = st.columns([1.57, 1])
        selected_stage = stage_control.radio("Training stage", [stage["stage"] for stage in stages], index=1, horizontal=True)
        selected_metric = metric_control.radio("Metric", ["Accuracy", "Loss"], horizontal=True)
        stage = next(stage for stage in stages if stage["stage"] == selected_stage)
        rows = stage["history"]
        metric = selected_metric.lower()
        tick_format = ".0%" if metric == "accuracy" else ".2f"
        hover_format = ".2%" if metric == "accuracy" else ".4f"
        fig = go.Figure()
        for label, field, color in (("Training", metric, MINT), ("Validation", f"val_{metric}", TEAL)):
            fig.add_scatter(
                x=[row["epoch"] for row in rows],
                y=[row[field] for row in rows],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.4),
                marker=dict(size=5),
                hovertemplate=f"{label} %{{y:{hover_format}}}<extra></extra>",
            )
        checkpoint = best_epoch if selected_stage == "Full fine-tuning" else max(rows, key=lambda row: row["val_accuracy"])["epoch"]
        fig.add_vline(x=checkpoint, line_width=1, line_dash="dot", line_color="#e2f4db")
        fig.update_layout(hovermode="x unified", xaxis_title="Epoch", yaxis_title=selected_metric)
        fig.update_xaxes(dtick=4 if len(rows) > 10 else 1)
        fig.update_yaxes(tickformat=tick_format)
        plot(fig, height=340, key="learning_curves")
        st.caption(f"Best {selected_stage.lower()} checkpoint · epoch {checkpoint} · selected by validation accuracy")
        provenance(notebook, f"cell {stage['source_cell']}")


def confusion_matrix(data, labels, notebook):
    with st.container(key="panel_matrix"):
        panel("Confusion matrix", f"Held-out test set · {data['total']} images")
        mode = st.radio("Cell values", ["Counts", "Row percentages"], horizontal=True)
        matrix = data["matrix"]
        percentages = [[100 * value / sum(row) for value in row] for row in matrix]
        normalized = mode == "Row percentages"
        values = percentages if normalized else matrix
        display = [[f"{value:.1f}%" if normalized else str(value) for value in row] for row in values]
        hover_data = [[(count, percent) for count, percent in zip(counts, percents)] for counts, percents in zip(matrix, percentages)]
        fig = go.Figure(go.Heatmap(
            x=labels,
            y=labels,
            z=values,
            text=display,
            texttemplate="%{text}",
            customdata=hover_data,
            hovertemplate=(
                "Actual: %{y}<br>Predicted: %{x}<br>%{customdata[0]} images"
                "<br>%{customdata[1]:.1f}% of actual class<extra></extra>"
            ),
            colorscale=[[0, "#102a24"], [.45, "#1d5044"], [.78, "#2c6e50"], [1, "#3b8056"]],
            textfont=dict(color="#f1fff3"),
            zmin=0,
            zmax=100 if normalized else max(map(max, matrix)),
            xgap=3,
            ygap=3,
            colorbar=dict(thickness=9, ticksuffix="%" if normalized else ""),
        ))
        fig.update_xaxes(title="Predicted class", tickangle=-18)
        fig.update_yaxes(title="Actual class", autorange="reversed")
        plot(fig, height=340, key="test_matrix")
        provenance(notebook, f"cell {data['matrix_cell']}")


def classification_report(test, notebook):
    with st.container(key="panel_report"):
        panel("Classification report", "Held-out test set · support is the number of actual images in each class.")
        st.dataframe(
            pd.DataFrame([
                {
                    "Class": row["label"], "Precision": f"{row['precision']:.2%}",
                    "Recall": f"{row['recall']:.2%}", "F1": f"{row['f1']:.2%}", "Support": row["support"],
                }
                for row in test["report"]
            ]),
            hide_index=True,
            width="stretch",
        )
        st.caption("Macro averages give each class equal weight. Weighted averages account for class support.")
        provenance(notebook, f"cells {test['source_cell']}–{test['matrix_cell']}")


def render(data):
    test, model = data["test"], data["model"]
    labels = [row["label"] for row in data["dataset"]["classes"]]
    validation_size = sum(row["validation"] for row in data["dataset"]["classes"])
    notebook = data["notebook"]
    checkpoint = data["training"][1]["history"][model["best_epoch"] - 1]
    macro = test["report"][-2]
    hero(
        "Model evaluation",
        "Model <em>Performance</em>",
        f"{model['architecture']} · {model['image_size'][0]} × {model['image_size'][1]} RGB input · Seed {model['seed']}",
    )
    metrics([
        ("Held-out test accuracy", f"{test['accuracy']:.2%}", f"{test['correct']} of {test['total']} images correct"),
        ("Validation accuracy", f"{model['validation_accuracy']:.2%}", f"{validation_size} validation images"),
        ("Macro F1", f"{macro['f1']:.2%}", "Held-out test set"),
        ("Training accuracy", f"{checkpoint['accuracy']:.2%}", f"Fine-tuning epoch {model['best_epoch']}"),
    ])

    curves, matrix = st.columns([1.12, 1])
    with curves:
        learning_curves(data["training"], model["best_epoch"], notebook)
    with matrix:
        confusion_matrix(test, labels, notebook)

    report, interpretation = st.columns([1.35, 1])
    with report:
        classification_report(test, notebook)
    with interpretation:
        with st.container(key="panel_interpretation"):
            panel("What the results show")
            class_rows = test["report"][:len(labels)]
            strongest = max(class_rows, key=lambda row: row["f1"])
            weakest = min(class_rows, key=lambda row: row["f1"])
            count, actual, predicted = max(
                (count, labels[i], labels[j])
                for i, row in enumerate(test["matrix"]) for j, count in enumerate(row) if i != j
            )
            takeaway = (
                f"{strongest['label']} had the highest test F1 ({strongest['f1']:.2%}). "
                f"{weakest['label']} had the lowest ({weakest['f1']:.2%}). "
                f"The most frequent error was {actual} predicted as {predicted} ({count} images)."
            )
            st.html(f'<div class="takeaway">{escape(takeaway)}</div>')
            training_gap = (checkpoint["accuracy"] - model["validation_accuracy"]) * 100
            test_gap = (model["validation_accuracy"] - test["accuracy"]) * 100
            st.markdown(
                f"At the selected checkpoint, training accuracy exceeded validation accuracy by "
                f"**{training_gap:.2f} percentage points**, consistent with a generalization gap. "
                f"Test accuracy was **{test_gap:.2f} points** below validation accuracy."
            )
            st.markdown(f"**{model['parameters']:,}** parameters · **{test['loss']:.4f}** held-out log loss")
            provenance(notebook, f"cells 40 and {model['parameters_cell']}–{test['matrix_cell']}")
