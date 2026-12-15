"""scikit-learn estimators with encrypted inference (same class names and parameters as scikit-learn).

XGBoost models are in ``ckksml.xgboost`` and PyTorch networks in ``ckksml.torch``; ``ckksml.sklearn`` needs
neither xgboost nor torch.
"""

from ..base import all_models
from . import linear_model as _linear_model
from .cluster import AffinityPropagation, Birch, BisectingKMeans, KMeans, MeanShift, MiniBatchKMeans
from .cross_decomposition import CCA, PLSCanonical, PLSRegression
from .discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from .dummy import DummyClassifier, DummyRegressor
from .ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomTreesEmbedding,
)
from .gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from .glm import GammaRegressor, PoissonRegressor, TweedieRegressor
from .isotonic import IsotonicRegression
from .kernel_ridge import KernelRidge
from .linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    ElasticNetCV,
    HuberRegressor,
    Lars,
    LarsCV,
    Lasso,
    LassoCV,
    LassoLars,
    LassoLarsCV,
    LassoLarsIC,
    LinearRegression,
    LogisticRegression,
    LogisticRegressionCV,
    MultiTaskElasticNet,
    MultiTaskElasticNetCV,
    MultiTaskLasso,
    MultiTaskLassoCV,
    OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV,
    Perceptron,
    QuantileRegressor,
    RANSACRegressor,
    Ridge,
    RidgeClassifier,
    RidgeClassifierCV,
    RidgeCV,
    SGDClassifier,
    SGDRegressor,
    TheilSenRegressor,
)
from .meta import (
    CalibratedClassifierCV,
    ClassifierChain,
    FixedThresholdClassifier,
    MultiOutputClassifier,
    MultiOutputRegressor,
    OneVsOneClassifier,
    OneVsRestClassifier,
    OutputCodeClassifier,
    RegressorChain,
    StackingClassifier,
    StackingRegressor,
    TransformedTargetRegressor,
    TunedThresholdClassifierCV,
    VotingClassifier,
    VotingRegressor,
)
from .naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from .neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    NearestCentroid,
    RadiusNeighborsClassifier,
    RadiusNeighborsRegressor,
)
from .neural_network import MLPClassifier, MLPRegressor
from .outlier import (
    BayesianGaussianMixture,
    EllipticEnvelope,
    GaussianMixture,
    IsolationForest,
    KernelDensity,
    OneClassSVM,
    SGDOneClassSVM,
)
from .rf import RandomForestClassifier, RandomForestRegressor
from .semi_supervised import LabelPropagation, LabelSpreading
from .svm import SVC, SVR, LinearSVC, LinearSVR, NuSVC, NuSVR
from .transformers import *  # noqa: F401,F403  (one class per supported scikit-learn transformer)
from .transformers import Pipeline, make_pipeline
from .tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor

for _name in ("PassiveAggressiveClassifier", "PassiveAggressiveRegressor"):  # removed in scikit-learn 1.10
    if hasattr(_linear_model, _name):
        globals()[_name] = getattr(_linear_model, _name)

__all__ = sorted(n for n in dir() if n[0].isupper()) + ["all_models", "make_pipeline"]
