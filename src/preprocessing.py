"""Fixed preprocessing rules for the bank-full reproduction (Table 6 and approved protocol)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

RAW_FEATURES = (
    "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome",
)
FEATURES = (
    "marital", "education", "default", "housing", "loan", "contact", "poutcome",
    "agecat", "balcat", "daycat", "monthcat", "durationcat", "campaigncat",
    "pdayscat", "previouscat", "jobcat",
)
YES_NO = {"no": 0, "yes": 1}
# Look up each raw label directly. A literal "unknown" has its own approved code.
CATEGORIES = {
    "job": {"blue-collar": 0, "technician": 0, "housemaid": 0, "services": 0,
            "entrepreneur": 1, "self-employed": 1, "student": 2, "unemployed": 2,
            "retired": 3, "unknown": 4, "management": 5, "admin.": 5},
    "marital": {"divorced": 0, "married": 1, "single": 2},
    "education": {"primary": 0, "secondary": 1, "tertiary": 2, "unknown": 3},
    "default": YES_NO,
    "housing": YES_NO,
    "loan": YES_NO,
    "contact": {"cellular": 0, "telephone": 1, "unknown": 2},
    "poutcome": {"failure": 0, "other": 1, "success": 2, "unknown": 3},
    "month": {"aug": 0, "sep": 0, "oct": 0, "nov": 1, "dec": 1, "jan": 1,
              "feb": 2, "mar": 2, "apr": 2, "may": 3, "jun": 3, "jul": 3},
}

# Each interval contains both limits. For example, 120 seconds gets code 0,
# and 121 seconds starts code 1. Infinity leaves the final interval open-ended.
INF = np.inf
INTERVALS = {
    "age": [(18, 29, 0), (30, 39, 1), (40, 49, 2), (50, 59, 3), (60, INF, 4)],
    "balance": [(-INF, 0, 0), (1, 1000, 1), (1001, 10000, 3),
                (10001, 25000, 2), (25001, INF, 4)],
    "day": [(1, 7, 0), (8, 14, 1), (15, 21, 2), (22, 28, 3), (29, 31, 4)],
    "duration": [(0, 120, 0), (121, 240, 1), (241, 360, 2),
                 (361, 480, 3), (481, 600, 4), (601, INF, 5)],
    "campaign": [(1, 5, 0), (6, 10, 1), (11, 15, 2), (16, 20, 3),
                 (21, 25, 4), (26, INF, 5)],
    "pdays": [(-1, -1, 4), (1, 100, 0), (101, 200, 1), (201, 300, 2), (301, INF, 3)],
    "previous": [(0, 0, 0), (1, 50, 1), (51, 100, 2), (101, 150, 3),
                 (151, 200, 4), (201, 275, 5)],
}
RENAMED = {"age": "agecat", "balance": "balcat", "day": "daycat", "month": "monthcat",
           "duration": "durationcat", "campaign": "campaigncat", "pdays": "pdayscat",
           "previous": "previouscat", "job": "jobcat"}


def require_coverage(raw, codes):
    """Report raw values that did not match any approved rule."""
    uncovered = raw[codes.isna()]
    if not uncovered.empty:
        examples = uncovered.unique()[:5].tolist()
        raise ValueError(f"{raw.name}: unmapped or missing values {examples}")


def encode_target(y):
    """Encode the outcome independently, preserving original observation IDs."""
    codes = y.map(YES_NO)
    require_coverage(y, codes)
    return codes.astype("int64")


def check_columns(frame):
    if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != RAW_FEATURES:
        raise ValueError("Expected the 16 raw predictor columns in CSV order, excluding y.")


class BankMarketingPreprocessor(TransformerMixin, BaseEstimator):
    """Apply the approved fixed rules. Fit records schema only, so folds share no learned values."""

    def fit(self, X, y=None):
        """Remember the training schema. All codes and cutoffs are already fixed."""
        check_columns(X)
        self.feature_names_in_ = X.columns.to_numpy(copy=True)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X):
        """Return the 16 encoded predictors with the original row IDs."""
        check_is_fitted(self, "feature_names_in_")
        check_columns(X)
        encoded = pd.DataFrame(index=X.index)

        # Convert text labels to their approved numeric codes.
        for name, mapping in CATEGORIES.items():
            codes = X[name].map(mapping)
            require_coverage(X[name], codes)
            encoded[name] = codes

        # Start each numeric column empty so uncovered values trigger an error.
        for name, intervals in INTERVALS.items():
            values = X[name]
            if not pd.api.types.is_integer_dtype(values.dtype):
                raise ValueError(f"{name}: expected raw integer values.")
            codes = pd.Series(np.nan, index=X.index, dtype="float64")
            for lower, upper, code in intervals:
                in_interval = values.between(lower, upper)
                codes.loc[in_interval] = code
            require_coverage(values, codes)
            encoded[name] = codes

        encoded = encoded.rename(columns=RENAMED)
        ordered_features = encoded[list(FEATURES)]
        return ordered_features.astype("float64")

    def get_feature_names_out(self, input_features=None):
        """Let a pipeline report the engineered column names in output order."""
        check_is_fitted(self, "feature_names_in_")
        if input_features is not None and tuple(input_features) != RAW_FEATURES:
            raise ValueError("Input feature names must match the fitted raw schema.")
        return np.asarray(FEATURES, dtype=object)
