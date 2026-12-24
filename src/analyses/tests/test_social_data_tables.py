"""Behavior tables: monkey ids, entries with several partners, and exact behavior names.

Run from src/:  python -m unittest analyses.tests.test_social_data_tables
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[2]
for path in (SRC, SRC / 'analyses'):       # social_data_processor imports from both roots
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analyses.data_readers.social_data_reader import extract_monkey_ids  # noqa: E402
from analyses.social_data_processor import (  # noqa: E402
    Affiliative, Agonistic, Submissive, extract_specific_social_behavior)


def rows(*events):
    df = pd.DataFrame(events, columns=['Focal Name', 'Social Modifier', 'Behavior'])
    df['Behavior Abbrev'] = 'AOA'
    return df


class ExtractMonkeyIds(unittest.TestCase):
    def test_id_inside_or_outside_parentheses(self):
        for name, expected in (('Bixby (67G)', '67G'), ('70G (Siri)', '70G'), ('Yanny (7124)', '7124'),
                               ('G942', 'G942'), ('Juvenile Unknown', 'Juvenile Unknown')):
            self.assertEqual(extract_monkey_ids(name), expected)

    def test_every_partner_is_kept(self):
        self.assertEqual(extract_monkey_ids('Cortana (81G),72X'), '81G,72X')
        self.assertEqual(extract_monkey_ids('35Y,59E,70G (Siri)'), '35Y,59E,70G')


class ExtractBehavior(unittest.TestCase):
    def test_non_contact_aggression_is_not_affiliation(self):
        data = rows(('69X', '94B', 'Non-contact aggression'), ('69X', '94B', 'Contact'),
                    ('69X', '94B', 'Crouch contact'))
        self.assertEqual(list(extract_specific_social_behavior(data, list(Affiliative))['Behavior']), ['Contact'])
        self.assertEqual(list(extract_specific_social_behavior(data, list(Agonistic))['Behavior']),
                         ['Non-contact aggression'])

    def test_hyphen_spelling_and_single_behavior(self):
        data = rows(('68E', 'G942', 'Crouch no-contact'), ('68E', None, 'Move away'))
        self.assertEqual(len(extract_specific_social_behavior(data, list(Submissive))), 1)
        self.assertEqual(len(extract_specific_social_behavior(data, Submissive.CROUCH_NO_CONTACT)), 1)

    def test_partners_become_separate_rows(self):
        data = rows(('69X', '81G,72X', 'Proximity'))
        self.assertEqual(list(extract_specific_social_behavior(data, list(Affiliative))['Social Modifier']),
                         ['81G', '72X'])


if __name__ == '__main__':
    unittest.main()
