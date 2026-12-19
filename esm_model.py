import sys
import argparse
import pickle
import pandas as pd
import numpy as np

from Bio import SeqIO # type: ignore
import esm
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt


pretrained_model_path = "models_pretrained/esm2_t33_650M_UR50D.pt"


def TSNE_plot(X, outputDir, pool_method, y=None, seed=42):
    """
    Generate a t-SNE plot of the data (X). If the labels (y) are specified,
    colour points based on their labels. Save the file to the specified
    output directory.

    Inputs:
        X = The dataset to which we would like to apply dimension
        reduction. Must be a numpy array.

        outputDir = The directory to save the plot.

        pool_method = The pooling function that was used (e.g. 'max')
        
        y = Labels assigned to each observation in X.

        seed = Set seed for t-SNE algorithm.
    
    Returns:
        None. Just saves the t-SNE plot to the specified output directory.
    """

    print(f'Making TSNE plots for {pool_method}-pooling!')

    tsne = TSNE(n_components=2, random_state=seed)

    X_tsne = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(11, 6))

    if y is not None:
        unique_labels = sorted(set(y))

        cmap = plt.colormaps['viridis']
        positions = np.linspace(0, 1, len(unique_labels))
        label_to_color = dict(zip(unique_labels, cmap(positions)))

        colors = [label_to_color[label] for label in y]

        ax.scatter(
            X_tsne[:, 0],
            X_tsne[:, 1],
            c=colors
        )

        handles = [
            plt.Line2D(
                [0], [0],
                marker='o',
                color='w',
                markerfacecolor=label_to_color[label],
                label=label,
                markersize=8
            )
            for label in unique_labels
        ]

        ax.set_title(
            f't-SNE Visualization ({pool_method} Pooling) by Protein Family'
        )

        ax.set_xlabel('t-SNE Component 1')
        ax.set_ylabel('t-SNE Component 2')

        ax.legend(
            handles=handles,
            title='Protein Family',
            loc='center left',
            bbox_to_anchor=(1.02, 0.5),
            fontsize=9,
            title_fontsize=10
        )

        # Reserve space on the right for the legend
        fig.subplots_adjust(right=0.72)

        fig.savefig(
            f'{outputDir}/{pool_method}Pooled_viz_family.png',
            dpi=300,
            bbox_inches='tight'
        )

    else:
        ax.scatter(X_tsne[:, 0], X_tsne[:, 1], color='teal')

        ax.set_title(f't-SNE Visualization ({pool_method} Pooling)')
        ax.set_xlabel('t-SNE Component 1')
        ax.set_ylabel('t-SNE Component 2')

        fig.tight_layout()

        fig.savefig(
            f'{outputDir}/{pool_method}Pooled_viz.png',
            dpi=300,
            bbox_inches='tight'
        )

    plt.close(fig)

class ESM_model():
    """
    An object used to run the ESM model. Can be used to compute and 
    visualize the protein sequence embeddings.

    ===Attributes===
    self.fastaFile = .fasta file econtaining protein sequences.

    self.outputDir = The specified output directory.

    self.proteinFamilyFile = A .csv file containing a list of protein 
    ids and their corresponding family names.

    self.protein_families = A list dictionary mappping the protein IDs
    to their respective protein families.
    """

    def __init__(self, fastaFile, outputDir, proteinFamilyFile):
        """
        Initialize an ESM_model object.
        
        Inputs:
            fastaFile = .fasta file econtaining protein sequences.
        
            outputDir = The specified output directory.
        
            proteinFamilyFile = A .csv file containing a list of protein 
            ids and their corresponding family names.
        
        Returns:
            None.
        """

        self.fastaFile = fastaFile
        self.outputDir = outputDir
        self.proteinFamilyFile = proteinFamilyFile
        self.protein_families = pd.read_csv(self.proteinFamilyFile).drop_duplicates(
            subset='protid', keep='first'
        ).set_index('protid')['family'].to_dict()

    def load_fasta(self, fasta_file):
        """
        Extract the UniProt protein ID and sequence from each entry
        in the given .fasta file.
        
        Inputs:
            fasta_file = The given .fasta file.

        Outputs:
            list_tuples_protID_seq = A list of tuples where the first element of 
            each tuple is a UniProt protein id and the second element 
            is the corresponding sequence.

        """

        list_tuples_protID_seq = [
            (record.id.split('|')[1], record.seq)
            for record in SeqIO.parse(fasta_file, "fasta")
        ]

        return list_tuples_protID_seq

    def get_vectors(self, list_tuples_protID_seq):
        """
        Use a pretrained version of ESM2 to generate the per-residue embeddings of each
        AA protein sequence in the list_tuples_protID_seq.

        Inputs:
            list_tuples_protID_seq = A list of tuples where the first element of 
            each tuple is a UniProt protein id and the second element is the
            corresponding sequence.
        
        Ouputs:
            dict_protId_embedding = Dictionary with the UniProt protein ids as the keys
            and their associated representation vectors from the ESM model as the 
            values.
        """

        dict_protId_embedding = {}

        torch.serialization.add_safe_globals([argparse.Namespace])

        model, alphabet = esm.pretrained.load_model_and_alphabet_local(
            pretrained_model_path
        )

        model.eval()

        batch_converter = alphabet.get_batch_converter()

        for j in range(len(list_tuples_protID_seq)):

            data = [list_tuples_protID_seq[j]]
            protID = data[0][0]

            batch_labels, batch_strs, batch_tokens = batch_converter(data)

            with torch.no_grad():
                results = model(batch_tokens, repr_layers=[33], return_contacts=False)

            # Tensor containing embeddings of each residue. Drop the first and last
            # embeddings.
            embeddings_extra = results["representations"][33]
            embeddings = embeddings_extra[0, 1:-1]

            dict_protId_embedding[protID] = embeddings.cpu()

        return dict_protId_embedding

    def pool_representations(self, dict_protId_embedding, mean_max_param):
        """
        Pool the pre-residue embeddings using the specified pooling method.

        Inputs:
            dict_protId_embedding = Dictionary with the UniProt protein ids as the keys
            and their associated representation vectors from the ESM model as the 
            values.

            mean_max_param = string parameter denoting the pooling regime ('mean' or 
            'max').
        
        Outputs:
            dict_protId_pooled_embedding = Dictionary with the UniProt protein ids as 
            keys and the pooled embedding vectors (as a numpy object) as the values 
            (dimension = [1,1280]).
        """

        if mean_max_param not in ('mean', 'max'):
            raise ValueError(
                f"mean_max_param should either be 'mean' or 'max', not {mean_max_param}."
            )

        dict_protId_pool_embedding = {}
        
        for protID, embeddings in dict_protId_embedding.items():

            if mean_max_param == 'mean':
                pooled_embedding = embeddings.mean(0)

            else:
                pooled_embedding = embeddings.max(0).values

            dict_protId_pool_embedding[protID] = pooled_embedding.numpy()
            
        return dict_protId_pool_embedding
        
    def calculate_silhouette_score(self, family_data_file, pooled_vectors_dict):
        """
        Given a protein family metadata file and a pooled vector dictionary, calculate
        the silhouette score for each family. Return a dataframe with the family name 
        and corresponding score per row. Use the euclidean distance.

        Inputs:
            family_data_file = A .csv file containing a list of protein ids and their 
            corresponding family names (self.proteinFamilyFile).

            pooled_vectors_dict = A dictionary consisting of the pooled embeddings (entire
            protein sequence embeddings).
        
        Outputs: 
            silhouette_scores_df = Dataframe holding the silhouette scores for each protein
            family.
        """

        family_data = (
            pd.read_csv(family_data_file)
            .drop_duplicates(subset='protid', keep='first')
        )

        protein_ids = family_data['protid'].tolist()

        X = np.stack([
            np.asarray(pooled_vectors_dict[pid]).reshape(-1)
            for pid in protein_ids
        ])

        results = []

        for family in family_data['family'].dropna().unique():

            family_protein_ids = set(
                family_data.loc[
                    family_data['family'] == family, 'protid'
                ]
            )

            labels = np.array([
                int(pid in family_protein_ids)
                for pid in protein_ids
            ])

            score = silhouette_score(
                X,
                labels,
                metric='cosine'
            )

            results.append({
                'family': family,
                'silhouette_score': score
            })

        return pd.DataFrame(results)

    def _make_protein_family_list(self, prot_IDs):
        """
        Using proteinFamilyFile, return a list prot_fams_ordered with a particular
        ordering (specified in the Returns section).

        Inputs:
            prot_IDs: A list of all the protein IDs.
        
        Returns:
            prot_fams_ordered = List of protein family labels in the same
            order as the input protein IDs. Proteins without a corresponding
            family label are assigned 'unlabelled' as their family.
        """

        prot_fams_ordered = [self.protein_families.get(prot_id, 'unlabelled') for prot_id in prot_IDs]

        return prot_fams_ordered
    

def main():
    """
    Use all the functions above to create and save multiple t-SNE plots of the protein embeddings.

    Inputs:
        None.

    Returns:
        None.
    """
    fastaFile, outputDir, proteinFamilyFile = sys.argv[1], sys.argv[2], sys.argv[3]

    ESM = ESM_model(
        fastaFile=fastaFile,
        outputDir=outputDir,
        proteinFamilyFile=proteinFamilyFile
    )

    protID_seq_tuples = ESM.load_fasta(fasta_file=fastaFile)

    residue_embeddings = ESM.get_vectors(protID_seq_tuples)

    with open(f"{outputDir}/embeddings.pkl", "wb") as f:
        pickle.dump(residue_embeddings, f)

    meanPool_embeddings = ESM.pool_representations(
        dict_protId_embedding=residue_embeddings,
        mean_max_param='mean'
    )

    maxPool_embeddings = ESM.pool_representations(
        dict_protId_embedding=residue_embeddings,
        mean_max_param='max'
    )

    with open(f"{outputDir}/meanPooled_embeddings.pkl", "wb") as f:
        pickle.dump(meanPool_embeddings, f)

    with open(f"{outputDir}/maxPooled_embeddings.pkl", "wb") as f:
        pickle.dump(maxPool_embeddings, f)

    X_mean = np.stack(list(meanPool_embeddings.values()))
    X_max = np.stack(list(maxPool_embeddings.values()))

    mean_protein_ids = list(meanPool_embeddings.keys())
    y_mean = ESM._make_protein_family_list(mean_protein_ids)

    max_protein_ids = list(maxPool_embeddings.keys())
    y_max = ESM._make_protein_family_list(max_protein_ids)

    # Compute silhouette scores, write to .csv.
    mean_silhouettes = ESM.calculate_silhouette_score(
        family_data_file=ESM.proteinFamilyFile,
        pooled_vectors_dict=meanPool_embeddings
    )

    mean_silhouettes.to_csv(
        f'{outputDir}/meanPooled_silhouette.csv',
        index=False)

    max_silhouettes = ESM.calculate_silhouette_score(
        family_data_file=proteinFamilyFile,
        pooled_vectors_dict=maxPool_embeddings
    )

    # Mean-pooling, labelled.
    TSNE_plot(
        X=X_mean,
        outputDir=outputDir,
        pool_method='mean',
        y=y_mean,
        seed=42
    )

    # Max-pooling, labelled.
    TSNE_plot(
        X=X_max,
        outputDir=outputDir,
        pool_method='max',
        y=y_max,
        seed=42
    )

    max_silhouettes.to_csv(
        f'{outputDir}/maxPooled_silhouette.csv',
        index=False)

if __name__ == "__main__":
    main()
    