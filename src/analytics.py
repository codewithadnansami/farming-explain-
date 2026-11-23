"""
Data Analytics module for FarmExplain.
Generates genuine Plotly visualizations for dataset distributions, model evaluation metrics,
confusion matrix heatmaps, soil parameter distributions, and global feature importance.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Theme Colors
COLOR_PRIMARY_GREEN = "#226943"
COLOR_DEEP_GREEN = "#14412B"
COLOR_LIGHT_GREEN = "#AED36F"
COLOR_SOFT_BG = "#EFF7EF"
COLOR_MAIN_BG = "#FFFFFF"
COLOR_TEXT_MAIN = "#233027"
COLOR_TEXT_SEC = "#67776C"
COLOR_BORDER = "#DAE6DB"
COLOR_WARNING = "#E0AE4B"


def plot_crop_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot distribution of crop classes in training dataset."""
    counts = df['label'].value_counts().reset_index()
    counts.columns = ['Crop', 'Count']
    counts['Crop_Display'] = counts['Crop'].str.capitalize()

    fig = px.bar(
        counts,
        x='Crop_Display',
        y='Count',
        labels={'Crop_Display': 'Crop Type', 'Count': 'Number of Samples'},
        color_discrete_sequence=[COLOR_PRIMARY_GREEN],
    )
    fig.update_layout(
        title=dict(
            text="<b>Training Dataset: Crop Class Distribution</b> (Balanced 100 samples/crop)",
            font=dict(size=14, color=COLOR_TEXT_MAIN)
        ),
        paper_bgcolor=COLOR_MAIN_BG,
        plot_bgcolor="#F9FBF9",
        margin=dict(l=20, r=20, t=50, b=80),
        xaxis=dict(
            tickangle=-45,
            showgrid=False,
            tickfont=dict(size=11, color=COLOR_TEXT_MAIN)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=COLOR_BORDER,
            tickfont=dict(size=11, color=COLOR_TEXT_MAIN)
        ),
        height=380
    )
    return fig


def plot_confusion_matrix(conf_matrix: List[List[int]], classes: List[str]) -> go.Figure:
    """Plot interactive 22x22 confusion matrix heatmap from actual held-out test predictions."""
    display_classes = [c.capitalize() for c in classes]
    z_data = np.array(conf_matrix)

    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=display_classes,
        y=display_classes,
        colorscale=[
            [0.0, "#FFFFFF"],
            [0.1, "#EFF7EF"],
            [0.5, "#AED36F"],
            [1.0, COLOR_PRIMARY_GREEN]
        ],
        hoverongaps=False,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(
            text="<b>Confusion Matrix: Actual vs Predicted Crops (Held-Out Test Set)</b>",
            font=dict(size=14, color=COLOR_TEXT_MAIN)
        ),
        paper_bgcolor=COLOR_MAIN_BG,
        plot_bgcolor=COLOR_MAIN_BG,
        xaxis=dict(
            title="Predicted Crop",
            tickangle=-45,
            tickfont=dict(size=10, color=COLOR_TEXT_MAIN),
            showgrid=False
        ),
        yaxis=dict(
            title="Actual Crop",
            tickfont=dict(size=10, color=COLOR_TEXT_MAIN),
            autorange='reversed',
            showgrid=False
        ),
        height=550,
        margin=dict(l=80, r=20, t=50, b=80)
    )
    return fig


def plot_feature_importance(gini_importance: Dict[str, float], shap_importance: Dict[str, float]) -> go.Figure:
    """Plot comparison between Random Forest Gini Importance and Global Mean Absolute SHAP values."""
    features = list(gini_importance.keys())
    pretty_names = [f.upper() if len(f) <= 2 else f.capitalize() for f in features]

    gini_vals = [gini_importance[f] for f in features]
    shap_vals = [shap_importance.get(f, 0.0) for f in features]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name='Random Forest Gini Importance',
        x=pretty_names,
        y=gini_vals,
        marker_color=COLOR_PRIMARY_GREEN
    ))

    fig.add_trace(go.Bar(
        name='Global SHAP Importance (Mean |SHAP|)',
        x=pretty_names,
        y=shap_vals,
        marker_color=COLOR_LIGHT_GREEN
    ))

    fig.update_layout(
        title=dict(
            text="<b>Global Feature Importance: Random Forest (Gini) vs Explainable AI (SHAP)</b>",
            font=dict(size=14, color=COLOR_TEXT_MAIN)
        ),
        barmode='group',
        paper_bgcolor=COLOR_MAIN_BG,
        plot_bgcolor="#F9FBF9",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=COLOR_TEXT_MAIN)
        ),
        xaxis=dict(showgrid=False, tickfont=dict(size=12, color=COLOR_TEXT_MAIN)),
        yaxis=dict(
            title="Importance Weight",
            showgrid=True,
            gridcolor=COLOR_BORDER,
            tickfont=dict(size=11, color=COLOR_TEXT_MAIN)
        ),
        height=380,
        margin=dict(l=20, r=20, t=60, b=40)
    )
    return fig


def plot_feature_distribution_by_crop(df: pd.DataFrame, feature: str = 'N') -> go.Figure:
    """Plot boxplot distribution of a selected soil or weather feature across all crop types."""
    df_plot = df.copy()
    df_plot['Crop'] = df_plot['label'].str.capitalize()

    fig = px.box(
        df_plot,
        x='Crop',
        y=feature,
        color_discrete_sequence=[COLOR_PRIMARY_GREEN]
    )

    feature_title = feature.upper() if len(feature) <= 2 else feature.capitalize()

    fig.update_layout(
        title=dict(
            text=f"<b>Agronomic Distribution of {feature_title} across All Crops</b>",
            font=dict(size=14, color=COLOR_TEXT_MAIN)
        ),
        paper_bgcolor=COLOR_MAIN_BG,
        plot_bgcolor="#F9FBF9",
        xaxis=dict(
            tickangle=-45,
            showgrid=False,
            tickfont=dict(size=10, color=COLOR_TEXT_MAIN)
        ),
        yaxis=dict(
            title=f"{feature_title} Requirement",
            showgrid=True,
            gridcolor=COLOR_BORDER,
            tickfont=dict(size=11, color=COLOR_TEXT_MAIN)
        ),
        height=400,
        margin=dict(l=20, r=20, t=50, b=80)
    )
    return fig
