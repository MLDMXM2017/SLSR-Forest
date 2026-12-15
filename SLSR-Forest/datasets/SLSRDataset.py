import pandas as pd
import numpy as np
import os
from typing import List, Tuple, Optional, Generator
from sklearn.model_selection import StratifiedKFold

class GeneDatasetProcessor:
    def __init__(self, feature_file: str, label_folder: str):
        self.feature_file = feature_file
        self.label_folder = label_folder
        self.feature_data = None

        self.available_cell_lines = [
            '786O', 'A375', 'A549', 'Hela', 'HT29',
            'Jurkat', 'K562', 'Meljuso', 'OVCAR8', 'X293T'
        ]

    def load_features(self):
        if self.feature_data is None:
            print(f"Loading feature data from {self.feature_file}...")
            self.feature_data = pd.read_csv(self.feature_file, index_col=0)
            print(f"Feature data loaded. Shape: {self.feature_data.shape}")

    def get_cell_line_files(self, cell_lines: Optional[List[str]] = None) -> List[str]:
        if cell_lines is None:
            cell_lines = self.available_cell_lines

        valid_files = []
        for cell_line in cell_lines:
            file_path = os.path.join(self.label_folder, f"{cell_line}.csv")
            if os.path.exists(file_path):
                valid_files.append(cell_line)
            else:
                print(f"Warning: File {file_path} does not exist, skipping...")

        return valid_files

    def remove_zero_columns(self, x: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        non_zero_cols = np.where(np.any(x != 0, axis=0))[0]

        if len(non_zero_cols) == x.shape[1]:
            return x, []

        removed_cols = [col for col in range(x.shape[1]) if col not in non_zero_cols]
        x_filtered = x[:, non_zero_cols]

        print(f"  Removed {len(removed_cols)} all-zero columns: {x.shape} -> {x_filtered.shape}")

        return x_filtered, removed_cols

    def process_dataset(self, cell_line: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        self.load_features()

        file_path = os.path.join(self.label_folder, f"{cell_line}.csv")

        print(f"Processing dataset: {cell_line}")

        try:
            label_data = pd.read_csv(file_path)
            print(f"Loaded {len(label_data)} gene pairs from {file_path}")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None

        all_features = []
        all_labels = []
        missing_genes_count = 0

        for idx, row in label_data.iterrows():
            gene_a = str(row['Gene A']).strip()
            gene_b = str(row['Gene B']).strip()
            label = int(row['label'])

            if gene_a not in self.feature_data.index or gene_b not in self.feature_data.index:
                missing_genes_count += 1
                continue

            features_a = self.feature_data.loc[gene_a].values.astype(np.float32)
            features_b = self.feature_data.loc[gene_b].values.astype(np.float32)

            sample_features_ab = np.concatenate([features_a, features_b])
            all_features.append(sample_features_ab)
            all_labels.append(label)

        if missing_genes_count > 0:
            print(f"Warning: Skipped {missing_genes_count} gene pairs due to missing features")

        if len(all_features) == 0:
            print(f"Error: No valid samples constructed for {cell_line}")
            return None

        x = np.array(all_features, dtype=np.float32)
        y = np.array(all_labels, dtype=np.int32)

        print(f"Dataset shape: X={x.shape}, Y={y.shape}, "
              f"Positive={np.sum(y == 1)}, Negative={np.sum(y == 0)}")

        x_filtered, removed_cols = self.remove_zero_columns(x)

        all_cols = np.arange(x.shape[1])
        removed_set = set(removed_cols)
        kept_cols = [c for c in all_cols if c not in removed_set]
        self.last_kept_cols = kept_cols

        return x_filtered, y, kept_cols

    def iterate_datasets(self, cell_lines: Optional[List[str]] = None) -> Generator:
        valid_cell_lines = self.get_cell_line_files(cell_lines)

        if not valid_cell_lines:
            print("No valid cell line files found!")
            return

        print(f"Cell lines to process: {valid_cell_lines}")

        for cell_line in valid_cell_lines:
            result = self.process_dataset(cell_line)
            if result is not None:
                x, y, kept_cols = result
                yield cell_line, x, y

    def cross_validation_experiment(self,
                                    cell_lines: Optional[List[str]] = None,
                                    n_fold: int = 5,
                                    n_repeats: int = 5):
        valid_cell_lines = self.get_cell_line_files(cell_lines)

        print("Starting Cross-Validation Experiments")

        for cell_line in valid_cell_lines:
            print(f"Processing cell line: {cell_line}")

            result = self.process_dataset(cell_line)
            if result is None:
                print(f"Skipping {cell_line} due to processing error")
                continue

            x, y = result

            for repeat in range(n_repeats):
                skf = StratifiedKFold(n_splits=n_fold, shuffle=True, random_state=repeat)

                for fold, (train_idx, test_idx) in enumerate(skf.split(x, y)):
                    print(f"  Repeat {repeat + 1}/{n_repeats}, Fold {fold + 1}/{n_fold}: "
                          f"Train={len(train_idx)}, Test={len(test_idx)}")

            print(f"Completed processing for {cell_line}")


def main():
    feature_file = "genefeature_3405.csv"
    label_folder = "1.strong lethality and recovery"

    processor = GeneDatasetProcessor(feature_file, label_folder)

    for cell_line, x, y in processor.iterate_datasets(['A549', 'K562']):
        print(f"Dataset: {cell_line}, X shape: {x.shape}, Y shape: {y.shape}")

    processor.cross_validation_experiment(
        cell_lines=['A549', 'K562'],
        n_fold=5,
        n_repeats=5
    )


if __name__ == "__main__":
    main()
