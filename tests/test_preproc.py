import warnings

import numpy as np
import pandas as pd
import pytest

from multilift.exceptions import ModelNotFittedError
from multilift.preproc import OneHotPreprocessor, set_categorical_dtype


def test_set_categorical_dtype_1():
    # Create a sample DataFrame
    data = {"col1": ["a", "b", "c", "a"], "col2": [1, 2, 3, 4], "col3": ["x", "y", "z", "x"]}
    df = pd.DataFrame(data)

    # Call the function
    result_df, cat_features = set_categorical_dtype(df)

    # Check if the columns are correctly converted to categorical
    assert result_df["col1"].dtype.name == "category"
    assert result_df["col3"].dtype.name == "category"
    assert result_df["col2"].dtype.name != "category"

    # Check if the correct categorical columns are returned
    assert set(cat_features) == {"col1", "col3"}


def test_set_categorical_dtype_2():
    # Create a sample DataFrame with some columns already in category mode
    data = {
        "col1": pd.Series(["a", "b", "c", "a"], dtype="category"),
        "col2": [1, 2, 3, 4],
        "col3": ["x", "y", "z", "x"],
    }
    df = pd.DataFrame(data)

    # Call the function
    result_df, cat_features = set_categorical_dtype(df)

    # Check if the columns are correctly converted to categorical
    assert result_df["col1"].dtype.name == "category"
    assert result_df["col3"].dtype.name == "category"
    assert result_df["col2"].dtype.name != "category"

    # Check if the correct categorical columns are returned
    assert set(cat_features) == {"col1", "col3"}


def test_set_categorical_dtype_3():
    # Create a sample DataFrame with all columns in category mode
    data = {
        "col1": pd.Series(["a", "b", "c", "a"], dtype="category"),
        "col2": pd.Series([1, 2, 3, 4], dtype="category"),
        "col3": pd.Series(["x", "y", "z", "x"], dtype="category"),
    }
    df = pd.DataFrame(data)

    # Call the function
    result_df, cat_features = set_categorical_dtype(df)

    # Check if the columns are correctly converted to categorical
    assert result_df["col1"].dtype.name == "category"
    assert result_df["col2"].dtype.name == "category"
    assert result_df["col3"].dtype.name == "category"

    # Check if the correct categorical columns are returned
    assert set(cat_features) == {"col1", "col2", "col3"}


def test_set_categorical_dtype_string_columns():
    # pandas >= 3 infers "str" for string data; explicit "string" exists on pandas 2 and 3
    df = pd.DataFrame(
        {
            "obj": pd.Series(["a", "b", None, "a"], dtype=object),
            "inferred": ["x", "y", "z", "x"],
            "string": pd.Series(["p", "q", "p", "q"], dtype="string"),
            "num": [1, 2, 3, 4],
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result_df, cat_features = set_categorical_dtype(df)

    for col in ("obj", "inferred", "string"):
        assert result_df[col].dtype.name == "category"
    assert result_df["num"].dtype.name != "category"
    assert set(cat_features) == {"obj", "inferred", "string"}


class TestOneHotPreprocessor:
    """Test cases for OneHotPreprocessor class."""

    def test_basic_fit_transform(self):
        """Test basic fit and transform with mixed data types."""
        # Create a sample DataFrame with both categorical and numeric columns
        df = pd.DataFrame(
            {
                "cat_col1": ["a", "b", "c", "a", "b"],
                "cat_col2": ["x", "y", "z", "x", "y"],
                "num_col1": [1, 2, 3, 4, 5],
                "num_col2": [0.1, 0.2, 0.3, 0.4, 0.5],
            }
        )

        preprocessor = OneHotPreprocessor()
        result = preprocessor.fit_transform(df)

        # Check that the preprocessor is fitted
        assert preprocessor.is_fitted

        # Check that categorical columns are identified correctly
        assert set(preprocessor.categorical_cols) == {"cat_col1", "cat_col2"}
        assert set(preprocessor.numeric_cols) == {"num_col1", "num_col2"}

        # Check the shape of the result (should have more columns due to one-hot encoding)
        # With drop="first", we should have 2 + 2 + 2 = 6 columns
        # (2 numeric + 2 for cat_col1 + 2 for cat_col2)
        expected_columns = 2 + 2 + 2  # numeric + encoded cat_col1 + encoded cat_col2
        assert result.shape[0] == df.shape[0]
        assert result.shape[1] == expected_columns

        # Check that numeric columns are preserved
        assert "num_col1" in result.columns
        assert "num_col2" in result.columns

    def test_transform_without_fit(self):
        """Test that transform raises error when not fitted."""
        df = pd.DataFrame({"col1": ["a", "b", "c"], "col2": [1, 2, 3]})

        preprocessor = OneHotPreprocessor()

        with pytest.raises(ModelNotFittedError) as exc_info:
            preprocessor.transform(df)

        assert "OneHotPreprocessor must be fitted before transform" in str(exc_info.value)

    def test_drop_cols_parameter(self):
        """Test the drop_cols parameter functionality."""
        df = pd.DataFrame(
            {"keep_col": ["a", "b", "c"], "drop_col": ["x", "y", "z"], "num_col": [1, 2, 3]}
        )

        preprocessor = OneHotPreprocessor(drop_cols=["drop_col"])
        preprocessor.fit_transform(df)

        # Check that drop_col is not in the categorical or numeric columns
        assert "drop_col" not in preprocessor.categorical_cols
        assert "drop_col" not in preprocessor.numeric_cols

        # Check that keep_col and num_col are processed
        assert "keep_col" in preprocessor.categorical_cols
        assert "num_col" in preprocessor.numeric_cols

    def test_keep_cols_parameter(self):
        """Test the keep_cols parameter functionality."""
        df = pd.DataFrame(
            {"col1": ["a", "b", "c"], "col2": ["x", "y", "z"], "col3": [1, 2, 3], "col4": [4, 5, 6]}
        )

        preprocessor = OneHotPreprocessor(keep_cols=["col1", "col3"])
        preprocessor.fit_transform(df)

        # Check that only kept columns are processed
        assert "col1" in preprocessor.categorical_cols
        assert "col3" in preprocessor.numeric_cols
        assert "col2" not in preprocessor.categorical_cols
        assert "col4" not in preprocessor.numeric_cols

    def test_only_categorical_columns(self):
        """Test preprocessing with only categorical columns."""
        df = pd.DataFrame({"cat1": ["a", "b", "c", "a"], "cat2": ["x", "y", "z", "x"]})

        preprocessor = OneHotPreprocessor()
        result = preprocessor.fit_transform(df)

        # Check that all columns are identified as categorical
        expected_cat_cols = len(df.columns)
        assert len(preprocessor.categorical_cols) == expected_cat_cols
        assert len(preprocessor.numeric_cols) == 0

        # Result should only contain one-hot encoded columns
        assert result.shape[0] == df.shape[0]
        assert all(col.startswith("cat") for col in result.columns)

    def test_only_numeric_columns(self):
        """Test preprocessing with only numeric columns."""
        df = pd.DataFrame({"num1": [1, 2, 3, 4], "num2": [0.1, 0.2, 0.3, 0.4]})

        preprocessor = OneHotPreprocessor()
        result = preprocessor.fit_transform(df)

        # Check that all columns are identified as numeric
        expected_num_cols = len(df.columns)
        assert len(preprocessor.categorical_cols) == 0
        assert len(preprocessor.numeric_cols) == expected_num_cols

        # Result should have same shape and column names
        # Note: numeric columns are converted to float32
        assert result.shape == df.shape
        assert list(result.columns) == list(df.columns)
        # Check that values are preserved (with dtype conversion to float32)
        pd.testing.assert_frame_equal(result, df.astype(np.float32))

    def test_get_feature_names_out(self):
        """Test getting feature names after fitting."""
        df = pd.DataFrame({"cat_col": ["a", "b", "c", "a"], "num_col": [1, 2, 3, 4]})

        preprocessor = OneHotPreprocessor()

        # Should raise error before fitting
        with pytest.raises(ValueError) as exc_info:
            preprocessor.get_feature_names_out()
        assert "must be fitted before getting feature names" in str(exc_info.value)

        # After fitting, should return feature names
        preprocessor.fit(df)
        feature_names = preprocessor.get_feature_names_out()

        assert isinstance(feature_names, list)
        assert "num_col" in feature_names
        assert any("cat_col" in name for name in feature_names)

    def test_handle_unknown_categories(self):
        """Test handling of unknown categories during transform."""
        # Train data
        df_train = pd.DataFrame({"cat_col": ["a", "b", "c"], "num_col": [1, 2, 3]})

        # Test data with unknown category "d"
        df_test = pd.DataFrame({"cat_col": ["a", "b", "d"], "num_col": [4, 5, 6]})

        # With handle_unknown="ignore" (default), should handle gracefully
        preprocessor = OneHotPreprocessor(handle_unknown="ignore")
        preprocessor.fit(df_train)
        result = preprocessor.transform(df_test)

        # Should not raise error and should have same number of columns as training
        assert result.shape[1] == preprocessor.fit_transform(df_train).shape[1]
        assert result.shape[0] == df_test.shape[0]

    def test_category_dtype_handling(self):
        """Test handling of columns already with category dtype."""
        df = pd.DataFrame(
            {
                "cat_col": pd.Categorical(["a", "b", "c", "a"]),
                "obj_col": ["x", "y", "z", "x"],
                "num_col": [1, 2, 3, 4],
            }
        )

        preprocessor = OneHotPreprocessor()
        result = preprocessor.fit_transform(df)

        # Both categorical and object columns should be treated as categorical
        assert "cat_col" in preprocessor.categorical_cols
        assert "obj_col" in preprocessor.categorical_cols
        assert "num_col" in preprocessor.numeric_cols

        # Check the result has the expected shape
        assert result.shape[0] == df.shape[0]
        assert result.shape[1] > df.shape[1]  # More columns due to one-hot encoding

    def test_feature_order_preservation(self):
        """Test that feature order is preserved between fit and transform."""
        # Create training data with specific column order
        df_train = pd.DataFrame(
            {
                "num1": [1, 2, 3],
                "cat1": ["a", "b", "c"],
                "num2": [4, 5, 6],
                "cat2": ["x", "y", "z"],
            }
        )

        # Create test data with different column order
        df_test = pd.DataFrame(
            {
                "cat2": ["x", "y", "x"],  # Different order
                "num2": [7, 8, 9],
                "cat1": ["a", "b", "a"],
                "num1": [10, 11, 12],
            }
        )

        preprocessor = OneHotPreprocessor()
        result_train = preprocessor.fit_transform(df_train)
        result_test = preprocessor.transform(df_test)

        # Both results should have the same columns in the same order
        assert list(result_train.columns) == list(result_test.columns)

        # Feature names should be consistent
        feature_names = preprocessor.get_feature_names_out()
        assert list(result_train.columns) == feature_names
        assert list(result_test.columns) == feature_names

        # Numeric columns should come first, then categorical
        # Check that numeric columns are in the same order as during fit
        assert feature_names[0] == "num1"
        assert feature_names[1] == "num2"

    def test_missing_columns_in_transform(self):
        """Test that transform raises appropriate error when columns are missing."""
        df_train = pd.DataFrame(
            {"cat_col": ["a", "b", "c"], "num_col": [1, 2, 3], "extra_col": [4, 5, 6]}
        )

        df_test = pd.DataFrame(
            {"cat_col": ["a", "b", "a"], "num_col": [7, 8, 9]}  # Missing extra_col
        )

        preprocessor = OneHotPreprocessor()
        preprocessor.fit(df_train)

        # Should raise KeyError when a column from training is missing
        with pytest.raises(KeyError):
            preprocessor.transform(df_test)

    def test_extra_columns_in_transform(self):
        """Test that extra columns in transform data are ignored."""
        df_train = pd.DataFrame({"cat_col": ["a", "b", "c"], "num_col": [1, 2, 3]})

        df_test = pd.DataFrame(
            {
                "cat_col": ["a", "b", "a"],
                "num_col": [4, 5, 6],
                "extra_col": [7, 8, 9],  # Extra column not in training
            }
        )

        preprocessor = OneHotPreprocessor()
        preprocessor.fit(df_train)
        result = preprocessor.transform(df_test)

        # Extra column should be ignored
        assert "extra_col" not in result.columns

        # Result should have same columns as training
        train_result = preprocessor.transform(df_train)
        assert list(result.columns) == list(train_result.columns)

    def test_drop_cols_with_missing_columns(self):
        """Test that missing columns in drop_cols produce a warning but don't raise an error."""
        import logging

        # Create a DataFrame without the columns we'll try to drop
        df = pd.DataFrame(
            {
                "keep_col": ["a", "b", "c"],
                "num_col": [1, 2, 3],
            }
        )

        # Try to drop columns that don't exist (non_existent_col) and one that does (num_col)
        preprocessor = OneHotPreprocessor(
            drop_cols=["non_existent_col", "another_missing", "num_col"]
        )

        # This should not raise an error, just log a warning
        result = preprocessor.fit_transform(df)

        # Check that the existing column was dropped
        assert "num_col" not in result.columns
        assert "keep_col" in preprocessor.categorical_cols

        # The non-existent columns should not cause an error
        assert result.shape[0] == df.shape[0]

        # Test in transform as well
        df_test = pd.DataFrame(
            {
                "keep_col": ["d", "e", "f"],
                "num_col": [4, 5, 6],
                "extra_col": [7, 8, 9],
            }
        )

        # Transform should also handle missing columns gracefully
        result_test = preprocessor.transform(df_test)
        assert "num_col" not in result_test.columns
        assert "extra_col" not in result_test.columns  # Extra columns are ignored
        assert result_test.shape[0] == df_test.shape[0]
