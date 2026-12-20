# S2 Table B. Expanding-window tuning summary

Four folds use validation seasons 2021-22 through 2024-25. Lowest mean log loss is selected within each model.

The v1_discarded configuration was examined during v1 development and re-evaluated here without using 2025-26 for selection.


| model | config | pre_tuning | v1_discarded | log_loss | accuracy | draw_recall | n_pred_draw | mean_pred_draw | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | C=0.01 | False | False | 0.9746178764953498 | 0.5379202051043527 | 0.03344746970685 | 46.5 | 0.2464393281753089 | True |
| Logistic regression | C=0.1 | False | False | 0.9859113848797312 | 0.5315066305070844 | 0.0484538910179971 | 81.0 | 0.2489667620368561 | False |
| Logistic regression | C=1.0 | True | False | 1.0002306906738792 | 0.5250024068878253 | 0.0647512003505521 | 115.5 | 0.2538070121228347 | False |
| Random forest | max_depth=6, min_samples_leaf=20 | False | False | 0.972546754277268 | 0.5393973152885515 | 0.0285277598721461 | 35.0 | 0.2525333140444501 | False |
| Random forest | max_depth=6, min_samples_leaf=50 | False | False | 0.971408252909886 | 0.5394204464183009 | 0.0252264922664846 | 34.5 | 0.2531831182960039 | True |
| Random forest | max_depth=8, min_samples_leaf=20 | True | False | 0.974628336307796 | 0.537908639539478 | 0.0401610068585763 | 53.5 | 0.2523029544186592 | False |
| Random forest | max_depth=8, min_samples_leaf=50 | False | False | 0.9722529482365588 | 0.5391177099431349 | 0.0330311812472626 | 43.0 | 0.2527976054261185 | False |
| Random forest | max_depth=12, min_samples_leaf=20 | False | False | 0.9762986839051208 | 0.5367728698104998 | 0.0469691040491026 | 64.25 | 0.2526072435600393 | False |
| Random forest | max_depth=12, min_samples_leaf=50 | False | False | 0.9724047171940562 | 0.5406526479517072 | 0.0375742996174058 | 44.25 | 0.2527925919312227 | False |
| LightGBM | n_estimators=100, max_depth=3, num_leaves=7 | False | False | 0.9797311918365044 | 0.533544826879123 | 0.0530060669577597 | 73.25 | 0.2443350287323205 | True |
| LightGBM | n_estimators=100, max_depth=5, num_leaves=31 | False | False | 0.9904311707965534 | 0.5292755705261895 | 0.0810597131470795 | 109.5 | 0.2436373617166632 | False |
| LightGBM | n_estimators=200, max_depth=3, num_leaves=7 | True | False | 0.988941175896988 | 0.5290711413524584 | 0.085487101431876 | 109.5 | 0.2428766302547911 | False |
| LightGBM | n_estimators=200, max_depth=5, num_leaves=31 | False | False | 1.0111846291276028 | 0.5205402869260354 | 0.1094603016583276 | 145.25 | 0.2402136042995495 | False |
| LightGBM | n_estimators=400, max_depth=3, num_leaves=7 | False | False | 1.0087227621172528 | 0.5213501890500982 | 0.1096570307905169 | 148.0 | 0.2416858207233381 | False |
| LightGBM | n_estimators=400, max_depth=5, num_leaves=31 | False | False | 1.0501544636540054 | 0.5062515003976054 | 0.1274443511051344 | 187.75 | 0.2333021898003276 | False |
| MLP | alpha=0.01, hidden_layer_sizes=(32, 16) | False | False | 0.987487737333254 | 0.5233749443602554 | 0.0670339985289203 | 111.0 | 0.2557948078853519 | False |
| MLP | alpha=0.01, hidden_layer_sizes=(64, 32) | False | False | 1.000430970513 | 0.5201179875166919 | 0.0911972409349004 | 141.5 | 0.2428956084904239 | False |
| MLP | alpha=0.05, hidden_layer_sizes=(32, 16) | True | False | 0.988820023057869 | 0.5206656326426503 | 0.0709304875798803 | 116.0 | 0.2567597403572159 | False |
| MLP | alpha=0.05, hidden_layer_sizes=(64, 32) | False | False | 0.9965665533364207 | 0.5241385842248196 | 0.0670058833844286 | 104.25 | 0.2393449669766139 | False |
| MLP | alpha=0.5, hidden_layer_sizes=(32, 16) | False | False | 0.9864754374956476 | 0.5215217970262119 | 0.0624392954094282 | 105.75 | 0.2550389825353937 | True |
| MLP | alpha=0.5, hidden_layer_sizes=(64, 32) | False | False | 0.9968476607422928 | 0.5241964120491931 | 0.0763119535641724 | 114.75 | 0.2410313763019221 | False |
| XGBoost (reference) | n_estimators=100, max_depth=2 | False | False | 0.9741119295358658 | 0.5370871718505404 | 0.0292233206314395 | 38.0 | 0.2473080269992351 | True |
| XGBoost (reference) | n_estimators=100, max_depth=3 | True | False | 0.9779124706983566 | 0.5334523023601254 | 0.0385177857491414 | 56.75 | 0.2456950694322586 | False |
| XGBoost (reference) | n_estimators=100, max_depth=5 | False | False | 0.9850600361824036 | 0.5285910141187414 | 0.059379937424924 | 88.75 | 0.2446099817752838 | False |
| XGBoost (reference) | n_estimators=300, max_depth=2 | False | False | 0.9829173982143402 | 0.5322374491740312 | 0.0719215248175425 | 99.5 | 0.2458081431686878 | False |
| XGBoost (reference) | n_estimators=300, max_depth=3 | False | False | 0.9913505017757416 | 0.5210705837046817 | 0.0798780451338218 | 121.0 | 0.2457299754023552 | False |
| XGBoost (reference) | n_estimators=300, max_depth=5 | False | False | 1.0102836787700653 | 0.5191653913287021 | 0.11646813504121 | 165.5 | 0.2446058988571167 | False |
| XGBoost (reference) | n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0, min_child_weight=1 | False | True | 1.0272798389196396 | 0.5110665263794906 | 0.1166738375953971 | 169.0 | 0.2359550781548023 | False |
