from src.data import prepare_data


def test_target_and_customer_id_are_not_features(synthetic_telco_df):
    X_train, X_test, y_train, y_test = prepare_data(
        synthetic_telco_df
    )

    assert "Churn" not in X_train.columns
    assert "Churn" not in X_test.columns

    assert "customerID" not in X_train.columns
    assert "customerID" not in X_test.columns


def test_target_contains_expected_classes(synthetic_telco_df):
    X_train, X_test, y_train, y_test = prepare_data(
        synthetic_telco_df
    )

    expected_classes = {"Yes", "No"}

    assert set(y_train.unique()) == expected_classes
    assert set(y_test.unique()) == expected_classes


def test_train_test_split_keeps_all_rows(synthetic_telco_df):
    X_train, X_test, y_train, y_test = prepare_data(
        synthetic_telco_df
    )

    total_rows = len(X_train) + len(X_test)

    assert total_rows == len(synthetic_telco_df)
