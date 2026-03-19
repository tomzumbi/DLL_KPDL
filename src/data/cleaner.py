import pandas as pd

def clean_data(df):
    print("Cleaning data...")

    df = df.drop_duplicates()
    df = df.dropna()

    # FIX DATE FORMAT (QUAN TRỌNG)
    df['Order Date'] = pd.to_datetime(
        df['Order Date'],
        dayfirst=True,   # 👈 FIX CHÍNH
        errors='coerce'  # tránh crash nếu lỗi
    )

    # Nếu có dòng lỗi → drop
    df = df.dropna(subset=['Order Date'])

    return df