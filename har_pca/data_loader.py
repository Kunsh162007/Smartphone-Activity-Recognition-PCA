import os
import numpy as np

class HARDataLoader:
    """Loads the UCI Human Activity Recognition (HAR) dataset."""
    
    def __init__(self, data_path="UCI HAR Dataset"):
        self.data_path = data_path
        self.activity_labels = self._load_activity_labels()
        self.feature_names = self._load_feature_names()

    def _load_activity_labels(self):
        labels_file = os.path.join(self.data_path, "activity_labels.txt")
        labels = {}
        if os.path.exists(labels_file):
            with open(labels_file, 'r') as f:
                for line in f:
                    idx, name = line.strip().split()
                    labels[int(idx)] = name
        return labels

    def _load_feature_names(self):
        features_file = os.path.join(self.data_path, "features.txt")
        features = []
        if os.path.exists(features_file):
            with open(features_file, 'r') as f:
                for line in f:
                    # Some lines have double spaces or different formats
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        features.append(parts[1])
        return features

    def load_train_data(self):
        """Loads X_train and y_train."""
        x_path = os.path.join(self.data_path, "train", "X_train.txt")
        y_path = os.path.join(self.data_path, "train", "y_train.txt")
        
        print(f"Loading features from {x_path}...")
        # Using numpy.loadtxt for standard tabular data
        X = np.loadtxt(x_path)
        
        print(f"Loading labels from {y_path}...")
        y = np.loadtxt(y_path).astype(int)
        
        return X, y

    def get_activity_names(self, y_numeric):
        """Maps numeric labels to string activity names."""
        return [self.activity_labels[label] for label in y_numeric]

if __name__ == "__main__":
    # Test loader
    loader = HARDataLoader(r"c:\Users\Lenovo\ML_MODELS - Projects\PCA\UCI HAR Dataset")
    X, y = loader.load_train_data()
    print(f"Loaded X shape: {X.shape}")
    print(f"Loaded y shape: {y.shape}")
    print(f"Example activity labels: {loader.get_activity_names(y[:5])}")
