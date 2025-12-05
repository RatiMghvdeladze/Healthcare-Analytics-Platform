import os
import pandas as pd
def clean_data(path):
    if not os.path.exists(path):
        print(f"error: the file {path} does not exist so please check the path..")
        return

    input_file_path = path
    df = pd.read_csv(input_file_path)

    # just data cleaning and preprocessing
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

    # making sure that billing_amount is numeric
    df["billing_amount"] = pd.to_numeric(df["billing_amount"], errors="coerce")

    # handling missing values
    # for the numeric columns - fill with mean
    numeric_cols = df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].mean())

    text_cols = df.select_dtypes(include=["object"]).columns
    for col in text_cols:
        df[col] = df[col].fillna("Unknown")

    # this ones (optional) but ill be dropping the rows if there are >50% null values
    threshold = 0.5
    df = df.loc[:, df.isnull().mean() < threshold]  # drop columns with too many nulls
    df = df[df.isnull().mean(axis=1) < threshold]  # drop rows with too many nulls

    # handling outliers
    upper_limit = df["billing_amount"].quantile(0.95)
    df["billing_amount"] = df["billing_amount"].clip(upper=upper_limit)

    # normalizing name capitalization
    df["name"] = df["name"].str.title()

    # saving cleaned data in the data directory
    output_file_path = "../data/cleaned_data.csv"
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    df.to_csv(output_file_path, index=False)

    print(f"cleaned dataset is saved in: {output_file_path}")


if __name__ == "__main__":
    clean_data("../data/healthcare_dataset.csv")
