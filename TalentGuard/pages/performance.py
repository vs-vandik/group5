"""Model Performance - how well the model works and what it relies on."""
from __future__ import annotations

import asyncio
from datetime import datetime

import pandas as pd
from faicons import icon_svg
from shiny import module, reactive, render, ui
from shinywidgets import render_altair
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from pages.common import callout, caption, chart_card, html_table, kpi, kpi_row, page_header
from src.predict import load_model, retrain_model
from src.train_model import CV_FOLDS, classification_metrics
from src.visualizations import (
    confusion_matrix_chart,
    finalize,
    importance_bars,
    pr_curve_chart,
    roc_curve_chart,
)

# Starting position of the threshold slider; updated after a retrain.
_DEFAULT_THRESHOLD = int(round(load_model()["threshold"] * 100))


@module.ui
def performance_ui():
    return ui.div(
        page_header("Model Performance", "How accurate the model is, what it relies on, and how to tune the alert threshold."),
        ui.output_ui("model_summary"),
        ui.card(
            ui.input_slider(
                "threshold",
                ui.span(
                    "Alert threshold ",
                    ui.tooltip(
                        ui.span(icon_svg("circle-info"), class_="tg-help"),
                        "Employees whose predicted probability is at or above this value are flagged as high "
                        "risk. Lower it to catch more leavers at the cost of more false alarms.",
                    ),
                ),
                min=5,
                max=80,
                value=_DEFAULT_THRESHOLD,
                step=1,
                post="%",
                width="100%",
            ),
            ui.output_ui("threshold_note"),
        ),
        ui.output_ui("kpis"),
        ui.output_ui("summary_callout"),
        ui.layout_columns(
            chart_card("ROC curve", "roc_chart", "The dark dot is the selected threshold. The dashed diagonal is random guessing."),
            chart_card("Precision-recall curve", "pr_chart", ui.output_text("pr_note", inline=True)),
            col_widths={"sm": 12, "lg": 6},
        ),
        ui.layout_columns(
            chart_card("Confusion matrix", "confusion_chart"),
            chart_card(
                "What the model relies on",
                "importance_chart",
                "Permutation importance on the test set: how much the ROC AUC drops when a feature's values "
                "are shuffled. Whiskers show ±1 standard deviation over 20 shuffles.",
            ),
            col_widths={"sm": 12, "lg": 6},
        ),
        ui.card(
            ui.card_header("Model comparison"),
            ui.output_ui("comparison"),
            caption(
                f"{CV_FOLDS}-fold cross-validation on the training split. The model with the highest mean ROC AUC "
                "is kept and then evaluated once on the test split above."
            ),
        ),
        ui.accordion(
            ui.accordion_panel(
                "Retrain the model",
                ui.p(
                    "Retrains all candidate models on ",
                    ui.code("data/employee_attrition.csv"),
                    " and overwrites ",
                    ui.code("models/attrition_model.joblib"),
                    ". This takes about half a minute.",
                ),
                ui.input_action_button("retrain", "Retrain now", icon=icon_svg("arrows-rotate"), class_="btn-primary"),
                icon=icon_svg("arrows-rotate"),
            ),
            open=False,
            class_="mt-3",
        ),
    )


@module.server
def performance_server(input, output, session, bundle: reactive.Value):
    @reactive.calc
    def threshold() -> float:
        return input.threshold() / 100

    @reactive.calc
    def results():
        b = bundle()
        y_test, scores = b["test_labels"], b["test_scores"]
        metrics = classification_metrics(y_test, scores, threshold())
        tn, fp, fn, tp = confusion_matrix(y_test, (scores >= threshold()).astype(int), labels=[0, 1]).ravel()
        return metrics, (int(tn), int(fp), int(fn), int(tp))

    @render.ui
    def model_summary():
        b = bundle()
        trained_at = datetime.fromisoformat(b["trained_at"]).strftime("%d %b %Y, %H:%M UTC")
        return caption(
            ui.strong(b["model_name"]),
            f" trained on {b['n_train']:,} employees and tested on {b['n_test']:,} employees it never saw "
            f"({int(b['test_labels'].sum())} of whom left). Last trained {trained_at}.",
        )

    @render.ui
    def threshold_note():
        return caption(
            f"The model's default threshold, {bundle()['threshold']:.0%}, maximised the F1 score in "
            "cross-validation on the training data. Move the slider to explore the trade-off; the charts "
            "below follow it."
        )

    @render.ui
    def kpis():
        m = results()[0]
        y_test = bundle()["test_labels"]
        return kpi_row(
            kpi("ROC AUC", f"{m['roc_auc']:.2f}", help="How well the model ranks leavers above stayers. 0.5 = random, 1.0 = perfect. Independent of the threshold."),
            kpi("Recall", f"{m['recall']:.0%}", help="Share of actual leavers the model flags."),
            kpi("Precision", f"{m['precision']:.0%}", help="Share of flagged employees who actually left."),
            kpi("F1 score", f"{m['f1']:.2f}", help="Balance of precision and recall."),
            kpi(
                "Accuracy",
                f"{m['accuracy']:.0%}",
                help=f"Share of all test employees classified correctly. Note: always predicting 'stays' would already score {1 - y_test.mean():.0%}.",
            ),
        )

    @render.ui
    def summary_callout():
        tn, fp, fn, tp = results()[1]
        n_test = tn + fp + fn + tp
        return callout(
            "At a ",
            ui.strong(f"{threshold():.0%}"),
            " threshold the model flags ",
            ui.strong(f"{tp + fp}"),
            f" of {n_test} test employees. It catches ",
            ui.strong(f"{tp} of the {tp + fn}"),
            " people who actually left, and ",
            ui.strong(f"{fp}"),
            " of its flags are false alarms.",
        )

    @render_altair
    def roc_chart():
        b = bundle()
        metrics, (tn, fp, _, _) = results()
        fpr, tpr, thresholds = roc_curve(b["test_labels"], b["test_scores"])
        current_fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return finalize(roc_curve_chart(fpr, tpr, thresholds, (current_fpr, metrics["recall"])))

    @render_altair
    def pr_chart():
        b = bundle()
        metrics = results()[0]
        precision, recall, thresholds = precision_recall_curve(b["test_labels"], b["test_scores"])
        base_rate = float(b["test_labels"].mean())
        return finalize(pr_curve_chart(precision, recall, thresholds, base_rate, (metrics["recall"], metrics["precision"])))

    @render.text
    def pr_note():
        return (
            f"The dashed line is the precision of random flagging ({bundle()['test_labels'].mean():.0%}, "
            "the share of leavers)."
        )

    @render_altair
    def confusion_chart():
        return finalize(confusion_matrix_chart(*results()[1]))

    @render_altair
    def importance_chart():
        return finalize(importance_bars(bundle()["feature_importance"]))

    @render.ui
    def comparison():
        b = bundle()
        table = pd.DataFrame(b["cv_results"])
        table.insert(1, "Selected", ["Yes" if m == b["model_name"] else "" for m in table["model"]])
        for column in ["roc_auc_mean", "roc_auc_std", "average_precision"]:
            table[column] = table[column].map(lambda v: f"{v:.3f}")
        return html_table(
            table.rename(
                columns={
                    "model": "Model",
                    "roc_auc_mean": "ROC AUC (mean)",
                    "roc_auc_std": "ROC AUC (std)",
                    "average_precision": "Average precision",
                }
            )
        )

    @reactive.effect
    @reactive.event(input.retrain)
    async def _retrain():
        with ui.Progress() as progress:
            progress.set(message="Training and evaluating models...", detail="This takes about half a minute.")
            # Run in a worker thread so the app stays responsive for other users.
            new_bundle = await asyncio.to_thread(retrain_model)
        bundle.set(new_bundle)
        ui.update_slider("threshold", value=int(round(new_bundle["threshold"] * 100)))
        ui.notification_show("Model retrained and saved.", type="message")
