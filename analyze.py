import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

class AnalyzePredictions():
    """
    An object used to analyze the files created by the prediction model.

    ===Attributes===
        self.predicted_results_dir = Path to the directory which contains the reults
        of the E2EATP predictions.
        self.bindingSite_df = Pandas DataFrame containing protein IDs and their binding 
        sites.
    """

    def __init__(self):
        """
        Initialize an AnalyzePredictions object.
        
        Inputs:
            None.
        
        Returns:
            None.
        """

        self.predicted_results_dir = None
        self.prediction_results_df = None
        self.bindingSite_df = None

        self._all_positions_df = None
        
        return

    def load_data(self, predicted_results_dir, cutoff):
        """
        Iterate through the files in the predict_results folder (use the function
        os.listdir(<folder path>)) and read in each tsv file. Save any rows where
        the predicted probability is greater than or equal to the cutoff in a pandas
        dataframe that has the columns protid, Index, AA, Prob and return this 
        dataframe.

        Inputs:
            predicted_results_dir = Path to the directory which contains the reults
            of the E2EATP predictions.

            cutoff = A number between 0 and 1 specifying which AAs should be retained
            based on their predicted probability

        Returns:
            AA_above_cutoff_df = Pandas dataframe containing the AAs which have a predicted
            probability above the cutoff. Should include the columns 'protid', 'Index', 
            'AA', and 'Prob'.
        """

        results_df = pd.DataFrame({
            'Index': [],
            'protid': [],
            'AA': [],
            'Prob': []
        })

        for file in os.listdir(predicted_results_dir):
            prot_id = file[0:-4]
            file_df = pd.read_csv(predicted_results_dir + '/' + file, sep='\t')
            file_df['protid'] = prot_id
            results_df = pd.concat([results_df, file_df], axis=0)

        self.prediction_results_df = results_df

        AA_above_cutoff_df = results_df[results_df['Prob'] >= cutoff]

        return AA_above_cutoff_df

    def get_bindingSite_labels(self, protein_bindingSite_file):
        """
        Read the file protein_bindingSite.csv into a dataframe and return this dataframe,
        such that each row has a protein id and one binding site. A protein will have
        multiple binding sites, so a protein id will appear in multiple rows of the dataframe.

        Inputs:
            protein_bindingSite_file = csv file containing protein IDs and their binding sites.

        Outputs:
            protein_bindingSite_df = Pandas DataFrame containing protein IDs and their binding 
            sites.
        """
        
        binding_sites_df = pd.read_csv(protein_bindingSite_file, sep=',', index_col=None)

        self._all_positions_df = self._get_all_positions_df(
            proteins_dataset=binding_sites_df
        )

        binding_sites_df = binding_sites_df.drop(columns=['seq_length'])

        return binding_sites_df

    def calculate_metrics(self, predicted_results_dir, cutoff, bindingSite_dataframe):
        """
        Calculate the accuracy, precision, true positive rate, and false positive rate 
        for the predictions in that order.

        Inputs:
            predicted_results_dir = Path to the directory which contains the results
            of the E2EATP predictions.

            cutoff = A number between 0 and 1 specifying which AAs should be retained
            based on their predicted probability

            bindingSite_dataframe = Pandas DataFrame containing protein IDs and their binding 
            sites.

        Outputs:
            metrics = A tuple of the form (accuracy, precision, TPrate, FPrate).
        """

        predictions_df = self.load_data(
            predicted_results_dir=predicted_results_dir,
            cutoff=cutoff
        )

        # Add columns for true labels and predicted labels.
        true_pairs = pd.MultiIndex.from_frame(
            bindingSite_dataframe[['protid', 'binding_site']]
            .rename(columns={'binding_site': 'Index'})
        )

        pred_pairs = pd.MultiIndex.from_frame(
            predictions_df[['protid', 'Index']]
        )

        predictions_and_labels_df = self._all_positions_df.copy()

        predictions_and_labels_df['true_label'] = (
            pd.MultiIndex.from_frame(
                predictions_and_labels_df[['protid', 'Index']]
            ).isin(true_pairs).astype(int)
        )

        predictions_and_labels_df['pred_label'] = (
            pd.MultiIndex.from_frame(
                predictions_and_labels_df[['protid', 'Index']]
            ).isin(pred_pairs).astype(int)
        )

        # True negatives, false positives, false negatives, true positives.
        tn, fp, fn, tp = confusion_matrix(
            predictions_and_labels_df['true_label'],
            predictions_and_labels_df['pred_label'],
            labels=[0, 1]
        ).ravel()

        accuracy = (tp + tn) / (tp + fp + tn + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        true_pos_rate = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        false_pos_rate = fp / (fp + tn) if (fp + tn) > 0 else np.nan

        return (accuracy, precision, true_pos_rate, false_pos_rate)

    def _get_all_positions_df(self, proteins_dataset):
        """
        This is a helper function for self.calculate_metrics().
        
        Given a dataset specifying proteins ('protid') and their sequence lengths
        ('seq_length'), create a dataframe containing every residue index for each
        protein (more specific description in the Output section of the docstring).

        Inputs:
            proteins_dataset = Pandas dataframe pecifying proteins ('protid') and 
        their sequence lengths ('seq_length').

        Outputs:
            all_positions_df = A dataframe with two columns: 'protid', 'Index'. Each 
        row in the dataframe is then a pair (protein, i), which contains all pairs 
        (protein, i) for which 0 <= i < length of protein (0-indexing).
        """

        all_positions_df = pd.concat([
            pd.DataFrame({
                'protid': protid,
                'Index': range(seq_length)
            })
            for protid, seq_length in(
                proteins_dataset[['protid', 'seq_length']].
                drop_duplicates().
                itertuples(index=False, name=None)
            )
        ])

        return all_positions_df

def main():
    """
    Use all the functions defined in this file to load prediction 
    results, plot the distribution of predicted amino acids, calculate
    evaluation metrics and generate an ROC curve.
    
    Inputs:
        None.
        
    Returns:
        None.
    """
    analyze_pred = AnalyzePredictions()
    AA_above_cutoff = analyze_pred.load_data(
        predicted_results_dir='predict_results',
        cutoff=0.5
    )['AA']

    aa_counts = AA_above_cutoff.value_counts().sort_index()

    # Histogram of predicted amino acids
    plt.figure(figsize=(10, 5))
    plt.bar(aa_counts.index, aa_counts.values)

    plt.xlabel('Amino Acid')
    plt.ylabel('Count')
    plt.title('Distribution of Predicted Amino Acids')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(
                f'outputs/pred_AA_dist.png',
                dpi=300,
                bbox_inches='tight'
            )

    # ROC curve.
    bindingSite_df = analyze_pred.get_bindingSite_labels(
        protein_bindingSite_file='binding_sites.csv'
    )

    predictions_df = analyze_pred.prediction_results_df

    points = np.r_[
        np.sort(predictions_df['Prob'].unique())[::-1]
    ]

    tp_fp_rates = []

    for p in points:
        # Metrics at cutoff=p.
        metrics_p = analyze_pred.calculate_metrics(
            predicted_results_dir='predict_results',
            cutoff=p,
            bindingSite_dataframe=bindingSite_df       
        )

        # TPR and FPR at cutoff=p
        tp_p = metrics_p[2]
        fp_p = metrics_p[3]

        tp_fp_rates.append((fp_p, tp_p))

    tp_fp_rates.extend([(0, 0), (1, 1)])

    # Sort points by FPR
    tp_fp_rates.sort(key=lambda point: point[0])

    x, y = zip(*tp_fp_rates)

    # Full ROC curve
    plt.figure(figsize=(7, 7))

    plt.step(x, y, where='post')
    plt.plot([0, 1], [0, 1], linestyle='--', color='grey')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve for E2EATP ATP Binding Site Predictions')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig('outputs/ROC.png', dpi=300, bbox_inches='tight')

if __name__ == '__main__':
    main()
            

