"""Deriving training targets from the radiology reports.

train.csv has 4,407 studies and 58 labels. The other 4,349 carry a free-text
multilingual report and nothing else, so the reports are where supervision has
to come from. See docs/DATA.md and docs/LABEL_DERIVATION.md.
"""
