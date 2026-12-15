import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from multilift.exceptions import ModelNotFittedError
from multilift.typing import PandasDF

_logger = logging.getLogger(__name__)


def set_categorical_dtype(
    df: PandasDF, category_map: dict | None = None
) -> tuple[PandasDF, list[str]]:
    """
    Set categorical data type for object and string columns.

    Parameters
    ----------
    df : PandasDF
        The DataFrame. Its object and string columns are converted in place.
    category_map : dict, optional
        Mapping of column name to the categories to use for that column. Columns not listed
        use the categories found in the data.

    Returns
    -------
    PandasDF
        The DataFrame.
    list[str]
        The categorical columns: the converted object and string columns and any existing
        category columns.
    """
    # "string" also matches the default str dtype of pandas >= 3
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    category_map = category_map or {}
    for c in obj_cols:
        df[c] = pd.Categorical(df[c], categories=category_map.get(c))
    existing_cat_cols = df.select_dtypes(include="category").columns
    cat_features = set(existing_cat_cols).union(set(obj_cols))
    return df, list(cat_features)


def drop_na_columns(df: PandasDF) -> PandasDF:
    """
    Remove columns from a Pandas DataFrame if they contain more NaN values than non-NaN values.

    Parameters
    ----------
    df : PandasDF
        The input DataFrame.

    Returns
    -------
    PandasDF
        The DataFrame without the columns that are more than half missing.
    """
    columns_to_drop = df.columns[df.isnull().sum() > len(df) / 2]
    return df.drop(columns=columns_to_drop)


class OneHotPreprocessor:
    """
    Preprocessor for one-hot encoding categorical features.

    Parameters
    ----------
    oh_dtype: The data type for the one-hot encoded features
    drop: Whether to drop the first column (default is "first")
    handle_unknown: Whether to handle unknown categories
    keep_cols: The columns to keep
    drop_cols: The columns to drop
    """

    def __init__(
        self,
        oh_dtype=np.int32,
        drop: str = "first",
        handle_unknown: str = "ignore",
        keep_cols: list[str] | None = None,
        drop_cols: list[str] | None = None,
    ):
        self.categorical_cols = None
        self.numeric_cols = None
        self.cat_feature_names = None
        self.is_fitted = False

        self.keep_cols = keep_cols or []
        self.drop_cols = drop_cols or []

        self._ohe = OneHotEncoder(
            sparse_output=False,
            handle_unknown=handle_unknown,
            drop=drop,
            dtype=oh_dtype,
        )

    def __repr__(self) -> str:
        """Get important information about the preprocessor."""
        return (
            f"OneHotPreprocessor("
            f"num_numeric_cols={len(self.numeric_cols)}, "
            f"num_categorical_cols={len(self.categorical_cols)}, "
            f"is_fitted={self.is_fitted})"
        )

    @property
    def ohe(self) -> OneHotEncoder:
        """Return the OneHotEncoder."""
        return self._ohe

    def _handle_drop_cols(self, df: PandasDF) -> PandasDF:
        """
        Handle dropping columns with graceful error handling for missing columns.

        Parameters
        ----------
        df: DataFrame to drop columns from

        Returns
        -------
        DataFrame with specified columns dropped
        """
        if not self.drop_cols:
            return df

        # Check which columns actually exist
        existing_cols = set(df.columns)
        existing_cols_to_drop = [col for col in self.drop_cols if col in existing_cols]
        missing_cols = [col for col in self.drop_cols if col not in existing_cols]

        if missing_cols:
            _logger.warning(
                "The following columns in drop_cols were not found in the DataFrame: %s",
                missing_cols,
            )

        if existing_cols_to_drop:
            _logger.info("Dropping columns: %s", existing_cols_to_drop)
            df = df.drop(columns=existing_cols_to_drop)

        return df

    def fit(self, df: PandasDF) -> "OneHotPreprocessor":
        """
        Fit the preprocessor to the DataFrame.

        Parameters
        ----------
        df: The DataFrame to fit
        """
        df = self._handle_drop_cols(df)

        if self.keep_cols:
            _logger.info("Keeping columns: %s", self.keep_cols)
            df = df[self.keep_cols]

        _categorical_types = ["object", "category", "string"]

        self.categorical_cols = df.select_dtypes(include=_categorical_types).columns.tolist()
        self.numeric_cols = df.select_dtypes(exclude=_categorical_types).columns.tolist()

        if len(self.categorical_cols) > 0:
            cat_df = df[self.categorical_cols]
            # Convert category dtype to object to allow fillna with new values
            for col in cat_df.columns:
                if cat_df[col].dtype.name == "category":
                    cat_df[col] = cat_df[col].astype(object)
            cat_df = cat_df.fillna("<MISSING>")

            self._ohe.fit(cat_df)
            self.cat_feature_names = self._ohe.get_feature_names_out(self.categorical_cols)
        else:
            self.cat_feature_names = []

        self.is_fitted = True
        return self

    def fit_transform(self, df: PandasDF) -> PandasDF:
        """Fit the preprocessor to the DataFrame and transform it."""
        self.fit(df)
        return self.transform(df)

    def transform(self, df: PandasDF) -> PandasDF:
        """Transform the DataFrame."""
        df = self._handle_drop_cols(df)

        if not self.is_fitted:
            raise ModelNotFittedError(
                "OneHotPreprocessor must be fitted before transform. Call fit() first."
            )

        # Get numeric data
        num_df = (
            df[self.numeric_cols] if len(self.numeric_cols) > 0 else pd.DataFrame(index=df.index)
        )

        if len(self.numeric_cols) > 0:
            num_df = num_df.astype(np.float32)

        # Handle categorical data if present
        if len(self.categorical_cols) > 0:
            cat_df = df[self.categorical_cols]
            # Convert category dtype to object to allow fillna with new values
            for col in cat_df.columns:
                if cat_df[col].dtype.name == "category":
                    cat_df[col] = cat_df[col].astype(object)
            cat_df = cat_df.fillna("<MISSING>")
            cat_transformed = self._ohe.transform(cat_df)
            cat_df = pd.DataFrame(cat_transformed, columns=self.cat_feature_names, index=df.index)

            # Combine numerical and categorical
            if len(self.numeric_cols) > 0:
                return pd.concat([num_df, cat_df], axis=1)
            return cat_df
        return num_df

    def get_feature_names_out(self) -> list[str]:
        """Get the names of the output features."""
        if not self.is_fitted:
            raise ValueError("OneHotPreprocessor must be fitted before getting feature names.")

        feature_names = []
        feature_names.extend(self.numeric_cols)
        feature_names.extend(self.cat_feature_names)
        return feature_names

    def get_raw_feature_names_out(self) -> list[str]:
        """Get the names of the raw features."""
        if not self.is_fitted:
            raise ValueError("OneHotPreprocessor must be fitted before getting feature names.")
        return self.numeric_cols + self.categorical_cols
