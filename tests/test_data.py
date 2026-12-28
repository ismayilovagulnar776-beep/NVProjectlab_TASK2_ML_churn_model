from src.data import load_data, prepare_data


def test_load_data_reads_csv(tmp_path, synthetic_telco_df):
    file_path = tmp_path / "telco_test.csv"
    synthetic_telco_df.to_csv(file_path, index=False)

    df = load_data(file_path)

    assert not df.empty
    assert "Churn" in df.columns
    assert "TotalCharges" in df.columns
    assert "TotalServices" in df.columns
    assert "TenureGroup" in df.columns


def test_total_charges_is_numeric(tmp_path, synthetic_telco_df):
    file_path = tmp_path / "telco_test.csv"
    synthetic_telco_df.to_csv(file_path, index=False)

    df = load_data(file_path)

    assert df["TotalCharges"].dtype.kind in "fi"


def test_prepare_data_splits_dataset(synthetic_telco_df):
    X_train, X_test, y_train, y_test = prepare_data(
        synthetic_telco_df
    )

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
