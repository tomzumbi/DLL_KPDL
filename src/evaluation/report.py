def print_top_rules(rules):
    print("\nTop Association Rules:")
    print(rules.sort_values(by="lift", ascending=False).head(10))