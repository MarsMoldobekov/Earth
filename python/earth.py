import ctypes
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

from make_dataset import make_data_separated

_lib_path = os.path.join(os.path.dirname(__file__), '..', 'build', 'libearth.so')
_earth = ctypes.CDLL(_lib_path)

_Earth = _earth.Earth
_PredictEarth = _earth.PredictEarth
_FormatEarth = _earth.FormatEarth
_FreeEarth = _earth.FreeEarth

_Earth.argtypes = [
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
_PredictEarth.argtypes = [
        ctypes.POINTER(ctypes.c_double),    #double y[] (out)
        ctypes.POINTER(ctypes.c_double),    #const double x[] (in)
        ctypes.POINTER(ctypes.c_bool),  #const bool UsedCols[] (in)
        ctypes.POINTER(ctypes.c_int),   #const int Dirs[] (in)
        ctypes.POINTER(ctypes.c_double),    #const double Cuts[] (in)
        ctypes.POINTER(ctypes.c_double),    #const double Betas[] (in)
        ctypes.c_int,   #const int nPreds
        ctypes.c_int,   #const int nResp
        ctypes.c_int,   #const int nTerms
        ctypes.c_int]   #const int nMaxTerms
_FormatEarth.argtypes = [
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
_FreeEarth.argtypes = []

_Earth.restype = None
_PredictEarth.restype = None
_FormatEarth.restype = None
_FreeEarth.restype = None

def predict_earth(model_data, X):
    BestSet, Dirs, Cuts, Betas, nPreds, nResp, nTerms, nMaxTerms = model_data
    nSamples = X.shape[0]
    y_pred = np.empty(nSamples, dtype=np.float64)

    for i in range(nSamples):
        x_single = X[i:i+1, :]
        x_flat = np.ascontiguousarray(x_single, dtype=np.float64).ravel(order='F')
        x_ptr = x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        y_out = (ctypes.c_double * nResp)()
        _PredictEarth(y_out, x_ptr, BestSet, Dirs, Cuts, Betas, nPreds, nResp, nTerms, nMaxTerms)
        y_pred[i] = y_out[0]

    return y_pred

def main() -> None:
    X_train, y_train, X_test, y_test = make_data_separated(
            n_train=400,
            n_test=120,
            n_features=1,
            seed=0
    )

    fig = plt.figure(figsize=(7, 5))
    plt.scatter(X_train[:,0], y_train, s=12, alpha=0.5, label='train')
    plt.scatter(X_test[:,0], y_test, s=12, alpha=0.5, label='test')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Data')
    plt.legend()
    plt.show()

    nMaxTerms = 21
    nCases = X_train.shape[0]
    nResp = 1
    nPreds = X_train.shape[1]
    nMaxDegree = 1
    Penalty = 3.0 if nMaxDegree > 1 else 2.0
    Thresh = 0.001
    nMinSpan = 0
    nEndSpan = 0
    Prune = True
    nFastK = 20
    FastBeta = 1.0
    NewVarPenalty = 0.0
    LinPreds = (ctypes.c_int * nPreds)(*([0] * nPreds))
    AdjustEndSpan = 2.0
    AutoLinPreds = True
    UseBetaCache = True
    Trace = 3.0
    #sPredNames = ctypes.POINTER(ctypes.c_char_p(None))
    BestGcv = ctypes.c_double()
    nTerms = ctypes.c_int()
    iTermCond = ctypes.c_int()
    BestSet = (ctypes.c_bool * nMaxTerms)()
    bx = (ctypes.c_double * (nCases * nMaxTerms))()
    Dirs = (ctypes.c_int * (nMaxTerms * nPreds))()
    Cuts = (ctypes.c_double * (nMaxTerms * nPreds))()
    Residuals = (ctypes.c_double * (nCases * nResp))()
    Betas = (ctypes.c_double * (nMaxTerms * nResp))()
    
    x_data = np.ascontiguousarray(X_train, dtype=np.float64)
    x_flat = x_data.ravel(order='F')
    x_ptr = x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    y_data = np.ascontiguousarray(y_train.reshape(-1, 1), dtype=np.float64)
    y_flat = y_data.ravel(order='F')
    y_ptr = y_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    _Earth(ctypes.byref(BestGcv), ctypes.byref(nTerms), ctypes.byref(iTermCond),
           BestSet, bx, Dirs, Cuts, Residuals, Betas, x_ptr, y_ptr,
           None, nCases, nResp, nPreds, nMaxDegree, nMaxTerms, Penalty, Thresh,
           nMinSpan, nEndSpan, Prune, nFastK, FastBeta, NewVarPenalty, LinPreds,
           AdjustEndSpan, AutoLinPreds, UseBetaCache, Trace, None)

    print('Expression:')
    _FormatEarth(BestSet, Dirs, Cuts, Betas, nPreds, nResp, nTerms, nMaxTerms, 3, 0.0)
    
    model_data = (BestSet, Dirs, Cuts, Betas, nPreds, nResp, nTerms.value, nMaxTerms)
    y_pred_test = predict_earth(model_data, X_test)

    r2 = r2_score(y_test, y_pred_test)
    mse = mean_squared_error(y_test, y_pred_test)
    print(f'Test set R_sq = {r2:.5f}, MSE = {mse:.5f}')

    x_line = np.linspace(X_train.min(), X_train.max(), 300).reshape(-1,1)
    y_pred_line = predict_earth(model_data, x_line)

    fig = plt.figure(figsize=(7, 5))
    plt.scatter(X_train[:, 0], y_train, s=12, alpha=0.5, label='train')
    plt.scatter(X_test[:, 0], y_test, s=12, alpha=0.5, label='test')
    plt.plot(x_line[:, 0], y_pred_line, lw=2, color='r', label='Earth fit')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Earth (MARS) model fit')
    plt.legend()
    plt.show()
    
    _FreeEarth()

if __name__ == '__main__':
    main()

