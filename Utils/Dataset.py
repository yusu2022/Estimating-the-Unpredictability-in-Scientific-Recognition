from torch.utils.data import Dataset
import pandas as pd

class CustomDataset(Dataset):
    def __init__(self, df_):
        self.labels = df_['SB_T'].to_list()
        self.distances = df_['PS_Tam'].to_list()

        self.text = df_['Text'].to_list()
        self.ref_subfield_vec = df_['ref_subfield_vec'].to_list()
        self.fields = df_['field_code'].to_list()
        self.years = df_['year_code'].to_list()
        self.bib_vectors = df_['bib_vector'].to_list()
        
    def __len__(self):
        return len(self.text)

    def __getitem__(self, idx):
        return self.labels[idx], self.distances[idx], self.text[idx], self.ref_subfield_vec[idx], self.fields[idx], self.years[idx], self.bib_vectors[idx]