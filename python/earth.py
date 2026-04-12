import ctypes
import os
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array

class MARS(BaseEstimator, RegressorMixin):
    def __init__(self,
                 max_terms = 21,
                 max_degree = 1,
                 penalty = None,
                 thresh = 0.001,
                 n_min_span = 0,
                 n_end_span = 0,
                 prune = True,
                 n_fast_k = 20,
                 fast_beta = 1.0,
                 new_variable_penalty = 0.0,
                 adjust_end_span = 2.0,
                 auto_lin_preds = True,
                 use_beta_cache = True,
                 trace = 0.0) -> None:
        self.max_terms = max_terms
        self.max_degree = max_degree
        self.penalty = penalty
        self.thresh = thresh
        self.n_min_span = n_min_span
        self.n_end_span = n_end_span
        self.prune = prune
        self.n_fast_k = n_fast_k
        self.fast_beta = fast_beta
        self.new_variable_penalty = new_variable_penalty
        self.adjust_end_span = adjust_end_span
        self.auto_lin_preds = auto_lin_preds
        self.use_beta_cache = use_beta_cache
        self.trace = trace

        lib_path = os.path.join(os.path.dirname(__file__), '..', 'build', 'libearth.so')
        self._lib = ctypes.CDLL(lib_path)
        self._init_function_pointers()

        self.best_set_ = None
        self.dirs_ = None
        self.cuts_ = None
        self.betas_ = None
        self.n_terms_ = None
        self.n_max_terms_ = None
        self.n_preds_ = None
        self.n_resp_ = None
        self.is_fitted_ = False

    def _init_function_pointers(self):
        self._lib.Earth.argtypes = [
            ctypes.POINTER(ctypes.c_double),    #double* pBestGcv (out)
            ctypes.POINTER(ctypes.c_int),   #int* pnTerms (out)
            ctypes.POINTER(ctypes.c_int),   #int* piTermCond (out)
            ctypes.POINTER(ctypes.c_bool),  #bool BestSet[] (out)
            ctypes.POINTER(ctypes.c_double),    #double bx[] (out)
            ctypes.POINTER(ctypes.c_int),   #int Dirs[] (out)
            ctypes.POINTER(ctypes.c_double),    #double Cuts[] (out)
            ctypes.POINTER(ctypes.c_double),    #double Residuals[] (out)
            ctypes.POINTER(ctypes.c_double),    #double Betas[] (out)
            ctypes.POINTER(ctypes.c_double),    #const double x[] (in)
            ctypes.POINTER(ctypes.c_double),    #const double y[] (in)
            ctypes.POINTER(ctypes.c_double),    #const double WeightsArg[] (can be NULL)
            ctypes.c_size_t,    #const size_t nCases
            ctypes.c_int,   #const int nResp
            ctypes.c_int,   #const int nPreds
            ctypes.c_int,   #const int nMaxDegree
            ctypes.c_int,   #const int nMaxTerms
            ctypes.c_double,    #const double Penalty
            ctypes.c_double,    #const double Thresh
            ctypes.c_int,   #const int nMinSpan
            ctypes.c_int,   #const int nEndSpan
            ctypes.c_bool,  #const bool Prune
            ctypes.c_int,   #const int nFastK
            ctypes.c_double,    #const double FastBeta
            ctypes.c_double,    #const double NewVarPenalty
            ctypes.POINTER(ctypes.c_int),   #const int LinPreds[]
            ctypes.c_double,    #const double AdjustEndSpan
            ctypes.c_bool,  #const bool AutoLinPreds
            ctypes.c_bool,  #const bool UseBetaCache
            ctypes.c_double,    #const double Trace
            ctypes.POINTER(ctypes.c_char_p) #const char* sPredNames[]
        ]
        self._lib.PredictEarth.argtypes = [
            ctypes.POINTER(ctypes.c_double),    #double y[] (out)
            ctypes.POINTER(ctypes.c_double),    #const double x[] (in)
            ctypes.POINTER(ctypes.c_bool),  #const bool UsedCols[] (in)
            ctypes.POINTER(ctypes.c_int),   #const int Dirs[] (in)
            ctypes.POINTER(ctypes.c_double),    #const double Cuts[] (in)
            ctypes.POINTER(ctypes.c_double),    #const double Betas[] (in)
            ctypes.c_int,   #const int nPreds
            ctypes.c_int,   #const int nResp
            ctypes.c_int,   #const int nTerms
            ctypes.c_int    #const int nMaxTerms
        ]
        self._lib.FormatEarth.argtypes = [
            ctypes.POINTER(ctypes.c_bool),  #const bool UsedCols[] (in)
            ctypes.POINTER(ctypes.c_int),   #const int Dirs[] (in)
            ctypes.POINTER(ctypes.c_double),    #const double Cuts[] (in)
            ctypes.POINTER(ctypes.c_double),    #const double Betas[] (in)
            ctypes.c_int,   #const int nPreds
            ctypes.c_int,   #const int nResp
            ctypes.c_int,   #const int nTerms
            ctypes.c_int,   #const int nMaxTerms
            ctypes.c_int,   #const int nDigits
            ctypes.c_double #const double MinBeta
        ]
        self._lib.FreeEarth.argtypes = []

        self._lib.Earth.restype = None
        self._lib.PredictEarth.restype = None
        self._lib.FormatEarth.restype = None
        self._lib.FreeEarth.restype = None

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, accept_sparse=False, ensure_2d=True, dtype=np.float64)
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y.reshape(-1, 1), dtype=np.float64)

        n_cases, n_preds = X.shape
        n_resp = 1
        n_max_terms = self.max_terms
        n_max_degree = self.max_degree
        penalty = self.penalty
        if penalty is None:
            penalty = 3.0 if n_max_degree > 1 else 2.0
        lin_preds = (ctypes.c_int * n_preds)(*([0] * n_preds))
        
        x_flat = X.ravel(order='F')
        x_ptr = x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        y_flat = y.ravel(order='F')
        y_ptr = y_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        best_set = (ctypes.c_bool * n_max_terms)()
        bx = (ctypes.c_double * (n_cases * n_max_terms))()
        dirs = (ctypes.c_int * (n_max_terms * n_preds))()
        cuts = (ctypes.c_double * (n_max_terms * n_preds))()
        residuals = (ctypes.c_double * (n_cases * n_resp))()
        betas = (ctypes.c_double * (n_max_terms * n_resp))()
        best_gcv = ctypes.c_double()
        n_terms = ctypes.c_int()
        i_term_cond = ctypes.c_int()

        self._lib.Earth(
            ctypes.byref(best_gcv), ctypes.byref(n_terms), ctypes.byref(i_term_cond),
            best_set, bx, dirs, cuts, residuals, betas, x_ptr, y_ptr, None, n_cases,
            n_resp, n_preds, n_max_degree, n_max_terms, penalty, self.thresh, self.n_min_span,
            self.n_end_span, self.prune, self.n_fast_k, self.fast_beta, self.new_variable_penalty,
            lin_preds, self.adjust_end_span, self.auto_lin_preds, self.use_beta_cache, self.trace, None
        )

        self.best_set_ = np.array(best_set, dtype=bool)
        self.dirs_ = np.array(dirs, dtype=np.int32).reshape(n_max_terms, n_preds, order='F')
        self.cuts_ = np.array(cuts, dtype=np.float64).reshape(n_max_terms, n_preds, order='F')
        self.betas_ = np.array(betas, dtype=np.float64).reshape(n_max_terms, n_resp, order='F')
        self.n_terms_ = n_terms.value
        self.n_max_terms_ = n_max_terms
        self.n_preds_ = n_preds
        self.n_resp_ = n_resp
        self.is_fitted_ = True

        self._lib.FreeEarth()
        return self

    def predict(self, X):
        if not self.is_fitted_:
            raise RuntimeError('call fit before predict')

        X = check_array(X, dtype=np.float64, ensure_2d=True)
        n_samples, n_preds = X.shape
        if n_preds != self.n_preds_:
            raise ValueError(f'Expected {self.n_preds_} features, got {n_preds}')

        best_set_ct = (ctypes.c_bool * self.n_max_terms_)(*self.best_set_)
        dirs_flat = self.dirs_.ravel(order='F')
        cuts_flat = self.cuts_.ravel(order='F')
        betas_flat = self.betas_.ravel(order='F')
        dirs_ct = (ctypes.c_int * len(dirs_flat))(*dirs_flat.astype(np.int32))
        cuts_ct = (ctypes.c_double * len(cuts_flat))(*cuts_flat)
        betas_ct = (ctypes.c_double * len(betas_flat))(*betas_flat)

        y_pred = np.empty(n_samples, dtype=np.float64)
        for i in range(n_samples):
            x_single = X[i:i+1, :]
            x_flat = np.ascontiguousarray(x_single, dtype=np.float64).ravel(order='F')
            x_ptr = x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            y_out = (ctypes.c_double * self.n_resp_)()
            self._lib.PredictEarth(y_out, x_ptr, best_set_ct, dirs_ct, cuts_ct, betas_ct,
                                   self.n_preds_, self.n_resp_, self.n_terms_, self.n_max_terms_)
            y_pred[i] = y_out[0]
        
        return y_pred

    def score(self, X, y):
        y_pred = self.predict(X)
        return r2_score(y, y_pred)

    def __del__(self):
        if hasattr(self, '_lib'):
            self._lib.FreeEarth()

