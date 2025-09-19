def load_data(file_path):
    import pandas as pd
    return pd.read_csv(file_path)

def visualize_tree(tree, feature_names, class_names):
    from sklearn.tree import plot_tree
    import matplotlib.pyplot as plt

    plt.figure(figsize=(20,10))
    plot_tree(tree, feature_names=feature_names, class_names=class_names, filled=True)
    plt.show()

def log(message):
    import logging
    logging.basicConfig(level=logging.INFO)
    logging.info(message)