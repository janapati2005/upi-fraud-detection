import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import networkx as nx
from imblearn.over_sampling import SMOTE

print("All packages loaded successfully")
print(f"pandas {pd.__version__}, numpy {np.__version__}")
print(f"xgboost {xgb.__version__}, lightgbm {lgb.__version__}")
print(f"networkx {nx.__version__}")