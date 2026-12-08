"""Model Performance - how the clustering and attrition models work."""
from __future__ import annotations

import asyncio
from datetime import datetime

import pandas as pd
from faicons import icon_svg
from shiny import module, reactive, render, req, ui
from shinywidgets import render_altair
from sklearn.metrics import confusion_matrix

from pages.common import callout, caption, chart_card, html_table, kpi, kpi_row, page_header
from src.cluster_selection import CANDIDATES, CHOSEN_K, STABILITY_RUNS, silhouette_values
from src.predict import IS_BROWSER, retrain_model
from src.retention_research import PROFILES, TRAINING_SAMPLE_SIZE
from src.train_model import CV_FOLDS, classification_metrics
from src.visualizations import (
    confusion_matrix_chart,
    finalize,
    importance_bars,
    silhouette_chart,
    stability_chart,
)


def clustering_section():
    chosen = CANDIDATES[CHOSEN_K]
    return ui.div(
        ui.h4("Employee profiles: the clustering model", class_="tg-section"),
        caption(
            f"K-Means groups the {TRAINING_SAMPLE_SIZE:,} training employees into {CHOSEN_K} profiles using 11 "
            "workplace characteristics, weighted by their link to voluntary turnover in published research. The "
            "attrition label is not used to form the profiles; attrition rates are compared afterwards."
        ),
        ui.output_ui("cluster_kpis"),
        ui.layout_columns(
            chart_card(
                f"Silhouette diagram: {CHOSEN_K} profiles",
                "silhouette_plot",
                "Each horizontal line is one training employee, sorted within their profile. The silhouette "
                "compares the distance to the employee's own profile with the distance to the nearest other "
                "profile: values near 1 mean a clear fit, values near 0 mean the employee sits between two "
                "profiles, and values below 0 mean the employee is closer to another profile.",
            ),
            chart_card(
                "Stability: does the grouping come back?",
                "stability_plot",
                f"Each dot is one of {STABILITY_RUNS} refits on a random 80% of the training employees, compared "
                "with the full solution by the Adjusted Rand Index (1 = identical grouping, 0 = no better than "
                "chance). The black bar is the mean.",
            ),
            col_widths={"sm": 12, "lg": 6},
        ),
        ui.card(
            ui.card_header("Why four profiles, although three are more stable"),
            ui.output_ui("candidate_table"),
            ui.p(
                "Although the three-cluster solution achieved higher silhouette and stability scores, we selected the "
                "four-cluster solution because it provides more interpretable employee segments for HR "
                "decision-making."
            ),
            ui.p(
                "The additional cluster distinguishes employees with low and high job satisfaction (1.4 vs 3.5 out "
                "of 4), whereas the three-cluster solution mainly differentiates employees by seniority and training "
                "participation. The four-cluster model therefore offers more specific starting points for "
                "investigating employee retention, career development and working conditions."
            ),
            callout(
                ui.p(
                    ui.strong("Limitations. "),
                    "The profiles overlap to some extent and are less stable under resampling: in "
                    f"{sum(a < 0.5 for a in chosen.ari)} of {STABILITY_RUNS} refits the four-cluster solution "
                    "reshuffles. We therefore treat the profiles as exploratory workforce segments rather than "
                    "definitive employee categories.",
                    class_="mb-2",
                ),
                ui.p(
                    "The dataset is synthetic and may not fully represent the relationships between workplace "
                    "characteristics and attrition in real organizations. Applying the methodology to real "
                    "organizational data would be needed to confirm the profiles and their differences in attrition.",
                    class_="mb-0",
                ),
                kind="warning",
                icon="triangle-exclamation",
            ),
        ),
    )


@module.ui
def performance_ui(default_threshold: float):
    return ui.div(
        page_header(
            "Model Performance",
            "How the two models behind TalentGuard work: the clustering model that defines the employee profiles, "
            "and the classification model that estimates each employee's risk of leaving.",
        ),
        clustering_section(),
        ui.h4("Attrition risk: the classification model", class_="tg-section"),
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
                value=int(round(default_threshold * 100)),
                step=1,
                post="%",
                width="100%",
            ),
            ui.output_ui("threshold_note"),
        ),
        ui.output_ui("kpis"),
        ui.output_ui("summary_callout"),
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
        ) if not IS_BROWSER else None,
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

    @render.ui
    def cluster_kpis():
        chosen = CANDIDATES[CHOSEN_K]
        values = silhouette_values()
        silhouette = chosen.silhouette if values is None else float(values["Silhouette"].mean())
        boxes = [
            kpi("Profiles", f"{CHOSEN_K}", help="Number of employee profiles (clusters) the model distinguishes."),
            kpi(
                "Average silhouette",
                f"{silhouette:.2f}",
                help="How much closer employees are to their own profile than to the nearest other one, from -1 to 1. "
                "Low values mean the profiles overlap.",
            ),
            kpi(
                "Mean stability (ARI)",
                f"{chosen.ari_mean:.2f}",
                help=f"Average agreement between {STABILITY_RUNS} refits on 80% samples and the full solution. "
                "1 = identical grouping.",
            ),
        ]
        if values is not None:
            boxes.append(
                kpi(
                    "Closer to another profile",
                    f"{(values['Silhouette'] < 0).mean():.1%}",
                    help="Share of training employees with a negative silhouette: they sit closer to a different profile.",
                )
            )
        return kpi_row(*boxes)

    @render_altair
    def silhouette_plot():
        values = silhouette_values()
        req(values is not None)
        return finalize(silhouette_chart(values, {i: p.name for i, p in PROFILES.items()}))

    @render_altair
    def stability_plot():
        runs = pd.DataFrame(
            [
                {"Clusters": k, "Run": run, "ARI": ari}
                for k, candidate in CANDIDATES.items()
                for run, ari in enumerate(candidate.ari, start=1)
            ]
        )
        return finalize(stability_chart(runs, CHOSEN_K))

    @render.ui
    def candidate_table():
        table = pd.DataFrame(
            [
                {
                    "Clusters": f"{k} (chosen)" if k == CHOSEN_K else str(k),
                    "Silhouette": f"{c.silhouette:.3f}",
                    "Mean ARI": f"{c.ari_mean:.2f}",
                    "Worst refit": f"{c.ari_worst:.2f}",
                    "What separates the groups": c.separates,
                }
                for k, c in CANDIDATES.items()
            ]
        )
        return html_table(table)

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
