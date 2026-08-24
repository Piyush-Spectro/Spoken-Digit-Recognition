# Results

`original_training_log.csv` contains the values printed in the original notebook at commit `3ae7579`. It has 25 epochs, with training and validation accuracy recorded to four decimal places. The largest saved validation value is 0.9908 at epoch 25.

The original README reported about 99.17% validation accuracy and a 99.200% Kaggle score. The repository does not contain the matching full training log or a leaderboard export, so those figures remain reported results rather than reproduced measurements. The notebook was configured for 40 epochs, but only 25 are present in its saved output.

New training runs write their own history, split, settings and checkpoint under the selected output folder. The original validation split was stratified by digit, not grouped by speaker. These results alone do not establish performance on unseen speakers.
