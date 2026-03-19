def build_rfm(df):
    print("Building RFM features...")

    today = df['Order Date'].max()

    rfm = df.groupby('Customer ID').agg({
        'Order Date': lambda x: (today - x.max()).days,
        'Order ID': 'count',
        'Sales': 'sum'
    })

    rfm.columns = ['Recency', 'Frequency', 'Monetary']
    return rfm