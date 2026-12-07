"""
SHAP EXPLAINABILITY HELPERS
===========================
Shared utilities for computing and plotting SHAP explanations for the
Customer Churn Predictor scikit-learn pipeline (`prep` + `model`).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

TREE_MODEL_CLASSES = {
    "GradientBoostingClassifier",
    "RandomForestClassifier",
    "DecisionTreeClassifier",
    "ExtraTreesClassifier",
    "XGBClassifier",
    "LGBMClassifier",
    "CatBoostClassifier",
}


def is_tree_model(model) -> bool:
    """Return True if the estimator is a tree-based model supported by TreeExplainer."""
    return type(model).__name__ in TREE_MODEL_CLASSES


def clean_feature_names(prep) -> list[str]:
    """Strip ColumnTransformer prefixes (e.g. 'num__tenure' -> 'tenure')."""
    return [n.split("__", 1)[1] if "__" in n else n for n in prep.get_feature_names_out()]


def transform_for_shap(pipe, X_df):
    """
    Transform raw input features through the fitted preprocessor and build
    human-readable display values (numeric features inverted back to original scale).
    """
    prep = pipe.named_steps["prep"]
    X_t = prep.transform(X_df)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    X_t = np.asarray(X_t, dtype=float)

    display_data = X_t.copy()
    offset = 0
    for name, trans, cols in prep.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if name == "num":
            n_cols = len(cols)
            scaler = trans.named_steps.get("scaler") if hasattr(trans, "named_steps") else None
            if scaler is not None and hasattr(scaler, "inverse_transform"):
                display_data[:, offset : offset + n_cols] = scaler.inverse_transform(
                    X_t[:, offset : offset + n_cols]
                )
            offset += n_cols
        elif hasattr(trans, "get_feature_names_out"):
            offset += len(trans.get_feature_names_out(cols))
        else:
            offset += len(cols)

    display_data = np.round(display_data, 4)
    return X_t, display_data, clean_feature_names(prep)


def build_shap_explainer(pipe, background_X=None, max_background: int = 100, random_state: int = 42):
    """
    Build an appropriate SHAP explainer for the fitted pipeline's final estimator.
    Uses TreeExplainer for tree models (no background needed), LinearExplainer for
    linear models, and shap.Explainer as a general fallback.
    """
    mdl = pipe.named_steps["model"]
    if is_tree_model(mdl):
        return shap.TreeExplainer(mdl)

    if background_X is None:
        raise ValueError("background_X is required to explain non-tree models.")

    if hasattr(background_X, "columns"):
        bg_t, _, _ = transform_for_shap(pipe, background_X)
    else:
        bg_t = np.asarray(background_X, dtype=float)

    if len(bg_t) > max_background:
        bg_t = shap.sample(bg_t, max_background, random_state=random_state)

    if hasattr(mdl, "coef_"):
        return shap.LinearExplainer(mdl, bg_t)
    return shap.Explainer(mdl.predict_proba, bg_t)


def explain_samples(pipe, explainer, X_df) -> shap.Explanation:
    """Compute a normalized positive-class (Churn=1) shap.Explanation for X_df."""
    X_t, display_data, feature_names = transform_for_shap(pipe, X_df)
    sv = explainer(X_t)

    values = np.asarray(sv.values)
    base_values = np.asarray(sv.base_values)

    if values.ndim == 3:
        values = values[:, :, 1]
    if base_values.ndim == 2:
        base_values = base_values[:, 1]
    elif base_values.ndim == 0:
        base_values = np.full(len(X_t), float(base_values))

    return shap.Explanation(
        values=values,
        base_values=base_values,
        data=display_data,
        feature_names=feature_names,
    )


def save_shap_summary_plot(
    explanation: shap.Explanation,
    output_path: str = "models/shap_summary.png",
    max_display: int = 15,
) -> None:
    """Render and save a global SHAP beeswarm summary plot."""
    fig = plt.figure()
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title("SHAP Global Feature Impact (Test Set)")
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def create_shap_waterfall_figure(explanation_row: shap.Explanation, max_display: int = 12):
    """Render a per-customer SHAP waterfall plot and return the Matplotlib Figure."""
    fig = plt.figure()
    shap.plots.waterfall(explanation_row, max_display=max_display, show=False)
    return plt.gcf() or fig
