import numpy as np
import pandas as pd
from analyses.data_readers.excel_data_reader import ExcelDataReader
from analyses.enums.monkey_names import Zombies, BestFrans, Instigators

from data_readers.social_data_reader import SocialDataReader
from enums.behaviors import AffiliativeBehaviors as Affiliative
from enums.behaviors import AgonisticBehaviors as Agonistic
from enums.behaviors import IndividualBehaviors as Individual
from enums.behaviors import SubmissiveBehaviors as Submissive


def normalize_behavior(name):
    return name.strip().lower().replace('-', ' ')


def extract_specific_social_behavior(social_data, social_behavior):
    """Rows with a partner whose behavior is one of social_behavior (one enum member or a list of them).

    Names are compared in full: a substring match on 'contact' would also return 'Non-contact aggression'.
    """
    behaviors = social_behavior if isinstance(social_behavior, list) else [social_behavior]
    if not behaviors or not all(isinstance(b, (Agonistic, Submissive, Affiliative, Individual)) for b in behaviors):
        raise ValueError('Invalid social behavior')
    wanted = {normalize_behavior(b.value) for b in behaviors}
    specific_behavior = social_data[social_data['Behavior'].map(normalize_behavior).isin(wanted)]
    specific_behavior = specific_behavior[['Focal Name', 'Social Modifier', 'Behavior', 'Behavior Abbrev']]
    subset = specific_behavior.dropna(subset=['Social Modifier'])  # remove all nan
    return pd.DataFrame(expand_rows_on_comma(subset), columns=specific_behavior.columns)


def expand_rows_on_comma(df):
    # Splitting values with comma and creating new rows
    new_rows = []
    for index, row in df.iterrows():
        if ',' in row['Social Modifier']:
            modifiers = row['Social Modifier'].split(',')
            for modifier in modifiers:
                new_rows.append({col: row[col] for col in df.columns})
                new_rows[-1]['Social Modifier'] = modifier
        else:
            new_rows.append({col: row[col] for col in df.columns})
    return new_rows


def combine_edge_lists(edge_list1, edge_list2):
    # Concatenate the two edge lists
    combined_edge_list = pd.concat([edge_list1, edge_list2])
    # Group by 'Focal Name' and 'Social Modifier' and sum the weights
    combined_edge_list = combined_edge_list.groupby(['Focal Name', 'Social Modifier']).sum().reset_index()
    return combined_edge_list


def generate_edge_list_from_extracted_interactions(interaction_df):
    interaction_df = interaction_df[['Focal Name', 'Social Modifier']]
    edge_list = interaction_df.groupby(['Focal Name', 'Social Modifier']).size().reset_index(name='weight')
    return edge_list


def generate_edge_list_from_pairwise_interactions(interaction_df):
    if (interaction_df['Behavior Abbrev'].isin(['ISU', 'AOS'])).all():
        # Switch actor and receiver for the submissive social_data
        temp = interaction_df['Focal Name'].copy()
        interaction_df['Focal Name'] = interaction_df['Social Modifier']
        interaction_df['Social Modifier'] = temp
    interaction_df = interaction_df[['Focal Name', 'Social Modifier']]
    edge_list = interaction_df.groupby(['Focal Name', 'Social Modifier']).size().reset_index(name='weight')
    print(f'edge list {edge_list}')
    return edge_list


def partition_behavior_variance_from_excel_file(file_name):
    excel_data_reader = ExcelDataReader(file_name=file_name)
    beh = excel_data_reader.get_first_sheet()
    beh = beh.iloc[:, 1:]  # extract only the values
    beh_final, Sm_arrow_values, Sarrow_m_values = partition_behavior_variance(beh)
    return beh_final, Sm_arrow_values, Sarrow_m_values


def partition_behavior_variance(beh: pd.DataFrame):
    Sm_arrow = beh.sum(axis=1) / (beh.shape[1] - 1)  # average frequency of the monkey m submitting to other monkeys
    Sarrow_m = beh.sum(axis=0) / (beh.shape[0] - 1)  # average frequency of other monkeys submitting to the monkey m

    sum_Sm_arrow = Sm_arrow.sum()  # this should be the same as sum_Sarrow_m = Sarrow_m.sum()

    Sm_arrow_values = Sm_arrow.values.reshape(-1, 1)
    Sarrow_m_values = Sarrow_m.values.reshape(-1, 1)

    RSm_n = beh.values - ((Sm_arrow_values * Sarrow_m_values.T) / sum_Sm_arrow)
    np.fill_diagonal(RSm_n, 0)
    beh_final = pd.DataFrame(RSm_n, columns=beh.columns)
    # print(beh_final)  # this table is RSm->n
    return beh_final, Sm_arrow, Sarrow_m


def generate_feature_matrix_from_edge_list(edge_list, monkey_group):
    feature_df = pd.DataFrame({'Focal Name': monkey_group})
    for monkey in monkey_group:
        fill_in = pd.DataFrame({'Focal Name': monkey_group, 'Social Modifier': monkey, 'weight': 0})
        dim = edge_list[edge_list['Social Modifier'] == monkey]
        one_dim = pd.merge(fill_in, dim, how='left', on=['Focal Name', 'Social Modifier'])
        one_dim['weight'] = (one_dim['weight_x'] + one_dim['weight_y']).fillna(0)
        one_dim.drop(['weight_x', 'weight_y'], axis=1, inplace=True)
        one_dim['weight'] = one_dim['weight'].astype(int)
        one_dim.rename(columns={'weight': f'Behavior Towards {monkey}'}, inplace=True)
        one_dim.drop('Social Modifier', axis=1, inplace=True)
        feature_df = pd.merge(feature_df, one_dim, on='Focal Name')
    return feature_df


# Raw file, the sheet holding every video day, members, suffix of the frequency files
SOCIAL_DATA_SOURCES = {
    'zombies': ('ZombiesFinalRawData.xlsx', 'COMBINED', Zombies, ''),
    'bestfrans': ('BestFransFinalRawData.xlsx', 'Final', BestFrans, '_updated'),
    'instigators': ('Instigators_Social_Data_20260804.xlsx', 'Raw Data Fixed', Instigators, ''),
}
BEHAVIOR_CATEGORIES = {'agonism': Agonistic, 'submission': Submissive, 'affiliation': Affiliative}


def save_behavior_tables(group):
    """Write the feature matrix (total events, actor x receiver) and the count per specific behavior."""
    file_name, sheet_name, members, suffix = SOCIAL_DATA_SOURCES[group]
    monkeys = [member.value for name, member in members.__members__.items() if name != 'RANK']
    reader = SocialDataReader(file_name=f'{group}_social_data/{file_name}', sheet_name=sheet_name)
    folder = reader.file_path.parent
    for category, behaviors in BEHAVIOR_CATEGORIES.items():
        interactions = extract_specific_social_behavior(reader.social_data, list(behaviors))
        frequency = interactions.groupby(['Behavior', 'Focal Name', 'Social Modifier']).size().reset_index(name='Count')
        frequency.columns = ['Behavior', 'Actor', 'Receiver', 'Count']
        frequency.to_excel(folder / f'{group}_frequency_of_specific_behavior_{category}{suffix}.xlsx')
        edge_list = generate_edge_list_from_extracted_interactions(interactions)
        generate_feature_matrix_from_edge_list(edge_list, monkeys).to_excel(
            folder / f'{group}_feature_df_{category}.xlsx', index=False)


if __name__ == '__main__':
    for group_name in SOCIAL_DATA_SOURCES:
        save_behavior_tables(group_name)

    '''
    # Get genealogy matrix
    # excel_data_reader = ExcelDataReader(file_name='zombies_genealogy_matrix.xlsx')
    # genealogy_data = excel_data_reader.get_first_sheet()
    # print(genealogy_data)
    # genealogy_data['Focal Name'] = genealogy_data['Focal Name'].astype(str)
    '''
