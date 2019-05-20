# Data Science  
https://towardsdatascience.com/is-deep-learning-already-hitting-its-limitations-c81826082ac3  
> To avoid getting put out in the cold by an AI Winter, the best thing you can do is **be specific** about the problem you are trying to solve and understand its nature. After that, find approaches that provide an intuitive path to a solution for that particular problem.  

- Feature Selection  
  - PCA (Principal Component Analysis) 分散が大きくなる軸を探す。何番目までの軸を使うかで次元削減  
  - 各特徴を外した時にMSEがどのくらい増えるかによってVariable Importanceを計算  
  - Gini Coefficient を使う方法もある  
  - OOBを使う方法もある  
  - LASSOを使うと、Featureの係数が0になることが多いので、結果的にFeature Selectionになっている  

# Data

- Curse of dimensionality (次元の呪い)  
  [一言説明]  
  [発展]
  http://www.visiondummy.com/2014/04/curse-dimensionality-affect-classification/

- No Free Lunch Theorem

- Cross Validation

- SMOTE (Synthetic Minority Over-sampling Technique)
  - https://www.slideshare.net/ShumaIshigami/smote-resampling-method-slides-02192018
  - 1. ある少数派サンプルAについて、少数派サンプルの中からk 近傍を探す 2. サンプルAとその少数派近傍サンプルの特徴量の差をとる 3. とった差に0~1までの乱数をかけ、サンプルAに加える 4. 元のサンプルAとAの近傍の間に位置する新しいサンプルが SMOTEサンプルとなる

- Multicollinearity (多重共線性)  
  e.g. dummy variables not doing 'pd.get_dummies(df,drop_first=True)': Dummy Variable Trap  
  In this case, X becomes singular matrix (正則行列でない/逆行列が存在しない).
  https://www.algosome.com/articles/dummy-variable-trap-regression.html

- Boostrap Sampling  
  重複ありでランダムに標本を取り出すこと。極限的に、全標本の36%は選ばれないことになる(Out-of-Bag, OOB)。

- Gradient Descent (最急降下法)
  - https://mathwords.net/sgd

- Stochastic Gradient Descent (確率的勾配降下法)
  - 訓練データがランダムにシャッフルされる事により、確率的に局所解にはまりにくくなる効果がある。
  - https://shironeko.hateblo.jp/entry/2016/10/29/173634
  - This can be regarded as an online learning

# Models
- Microsoft Azure Machine Learning Studio アルゴリズムの選択方法
  https://docs.microsoft.com/ja-jp/azure/machine-learning/studio/algorithm-choice

## Supervised Learning
  
- Bagging (**B**ootstrap **Agg**regat**ing**)  
  Boostrap Samplingにより得た各標本を使って学習をし、その各結果をまとめる(単に平均を取るだけ)ことでPredictionをする。Ensemble methodsの一つ。  

- Boosting  
  弱学習器から強学習器を作る方法のこと。Ensemble methodsの一つ。    
  理論的にはERMで、loss functionをexponential lossとし、ensemble de classifiersをH_lambda (= lambda-enveloppe convexe de G)としたもの。  
  ただし、これはprobleme d'optimisation convexeであるにも関わらず、H_lambdaが無限次元である可能性があり、解くのが難しい。そこで、これをアルゴリズムとして近似解を計算可能なものにしたのが、次のAdaBoostである。M→+∞とすれば、きちんとBoostingの理論解に収束する。

- AdaBoost (**Ada**ptive **Boost**ing)    
  AdaBoostは前の分類機の間違いに応じて調整された次の分類機を作るという意味で適応的(Adaptive)である。　
　
  1. まず通常通りERM <img src="https://latex.codecogs.com/gif.latex?f_1(x)" /> を作る。  
  2. 各データのloss functionに重み<img src="https://latex.codecogs.com/gif.latex?w" />をつけて、<img src="https://latex.codecogs.com/gif.latex?f_2(x)" />を作る。<img src="https://latex.codecogs.com/gif.latex?f_1(x)" />で正しく分類できなかったデータに大きな重みをつける。  
  3. 同様に<img src="https://latex.codecogs.com/gif.latex?f_M(x)" />まで作る。  
  4. 誤分類の少ない学習器の重み<img src="https://latex.codecogs.com/gif.latex?\alpha" />を大きくして、<img src="https://latex.codecogs.com/gif.latex?f_1(x)" />から<img src="https://latex.codecogs.com/gif.latex?f_M(x)" />から、強学習器<img src="https://latex.codecogs.com/gif.latex?f(x)&space;=&space;sign(\sum^{M}_{m=1}\alpha_m&space;f_m(x))" />を作る。

  Reference: https://mathwords.net/adaboost　

- XG Boost  
  XGBoost stands for “Extreme Gradient Boosting”  
  XGBoostとは，Gradient BoostingとRandom Forestsを組み合わせたアンサンブル学習である。
  Ref: https://xgboost.readthedocs.io/en/latest/tutorials/model.html
- Linear Regression  
  Different from Econometrics?

- Logistic Regression  
  ベルヌーイ分布に基づく最尤推定?  
  Different from Econometrics?

- Lasso

- Ridge

- Decision Tree
  - https://dev.classmethod.jp/machine-learning/2017ad_20171211_dt-2/

- Random Forest
  - 各識別器で使用する特徴量を指定回数だけランダムに選択し、平均を取る。Baggingは標本自体を変えるという点で異なる。  
  - RF uses bagging & randomisation.  
  - Before splitting the data into each node of a decision tree bootstrap, it randomises the collection of predictive variables (data X). This randomisation enriches the rule.  

- k-NN

- Nadaraya-Watson estimator of the posterior probability  
  - The limit of k-Nearest Neighbours is that the nearest neighbour may be very far from X  
  - Nadaraya-Watson estimator attempts to overcome this limitation by putting a weight 1 to Y if the input X is within a space and weight 0 if it is not. That way put a bigger weight to observations close to X and a smaller one to observations far from X.

- Support Vector Machine (SVM, or Support Vector machine Classification, SVC)
  - 超平面を使って線形分離する  
  - RKHS (Reproducing Kernel Hilbert Space)  
  再生核ヒルベルト空間へ写像し、その特徴空間上でSVMで線形分離を行うことで、非線形分類問題にも対応できる  
  - Data split based on <img src="https://latex.codecogs.com/gif.latex?<x_i, x_j>" />.  
  - In case of non-linear separator, think about only features of the data, <img src="https://latex.codecogs.com/gif.latex?(\phi(X), Y)" />, instead of (X, Y).
  - http://rtokei.tech/machine-learning/機会学習アルゴリズム〜サポートベクトルマシン/

  - Vapnik's principle. ある問題を解く際 に，途中でそれよりも難しい問題を解いてはならない. SVMはkernelでdensityの計算を避けている。

- Neural Network  
  - http://nnadl-ja.github.io/nnadl_site_ja/chap3.html

- Quantile Regression  
  - https://devblog.thebase.in/entry/2018/12/06/110655
  - "年収など偏りがある分布を平均値ではなく、中央値で確認したい場合に利用されます。"
  - "各分位点での予測値の開きをみる"ことも。

- Pagerank  
  - https://math-fun.net/20180809/1195/

- kernel PCA
  - https://qiita.com/kenmatsu4/items/2a8573e3c878fc2da306
  - Keywords: eigenvector, eigenvalue
　- http://rtokei.tech/machine-learning/機械学習アルゴリズムカーネル主成分分析/

## Unsupervised Learning

- K-means

- Community Detection

- One-Class Support Vector Machine
  - クラス1とクラス2を分けるのではなく、写像先で原点に近いか否かで分ける

- MCMC
  - https://www.youtube.com/watch?v=-H28H1unn0M

- Recurrent Neural Network (RNN)
  - https://www.imagazine.co.jp/再帰型ニューラルネットワークの「基礎の基礎」/  

- Dynamic Time Warping
  - http://sinhrks.hatenablog.com/entry/2014/11/14/232603
  - Good example with Typhoon tracks: https://y-uti.hatenablog.jp/entry/2016/01/10/200944

# Evaluation Method
 - https://medium.com/thalus-ai/performance-metrics-for-classification-problems-in-machine-learning-part-i-b085d432082b
 - Confusion Matrix, Accuracy, Precision, Sensitivity, Specificity