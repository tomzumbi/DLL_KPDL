from mlxtend.frequent_patterns import apriori, association_rules

def create_basket(df):
    print("Creating basket...")

    basket = df.groupby(['Order ID', 'Product Name'])['Sales'] \
               .sum().unstack().fillna(0)

    # Lọc sản phẩm ít xuất hiện
    basket = basket.loc[:, basket.sum() > 10]

    # Convert về bool (fix warning)
    basket = basket > 0

    return basket

def run_association(basket, min_support, min_conf):
    print("Running Apriori...")

    freq = apriori(basket, min_support=min_support, use_colnames=True)
    rules = association_rules(freq, metric="confidence", min_threshold=min_conf)

    return rules