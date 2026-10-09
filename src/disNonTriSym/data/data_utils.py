import os
import math
import numpy as np
import hashlib
from typing import Union, List, Tuple
from scipy.stats import multivariate_normal
import scipy.io
import torch
import torch.nn as nn
import torch.optim as torch_optim
from torch.utils.data import Dataset, DataLoader, TensorDataset

from disNonTriSym.eqn.equation import Equation

def tensorHash(tensor: torch.Tensor) -> str:
    """Creates a unique hash for a tensor."""
    return hashlib.md5(tensor.cpu().numpy().tobytes()).hexdigest()

# Placeholder for unprocessed items
UNPROC_ITEM_PH = torch.tensor(float('-inf'), dtype=torch.double)

def _elim(tensor):
    """
    Private helper function to eliminate placeholder values from a tensor.

    @param tensor The input tensor.
    @return Tensor with placeholder values removed.
    """
    indices = (tensor == UNPROC_ITEM_PH.item())
    if tensor.dim() == 2:
        indices = torch.any(indices, dim=-1) # (B)
        return tensor[~indices, :]
    else:
        return tensor[~indices] if torch.any(indices) else tensor

def elimUnproc(tensors):
    """
    Eliminates entries marked as 'UNPROC_ITEM_PH' from a tensor or list of tensors.
    The dimension of tensors cannot be greater than two. If tensor.dim == 2, then 
    it applies 'or' along the last dimension (column) and picks rows that evaluate to 
    'True'.
    @param tensors A tensor or list/tuple of tensors to process.
    @return Processed tensor(s) with placeholder values removed.
    @throws ValueError If the input is neither a tensor nor a list/tuple of tensors.
    """
    if isinstance(tensors, (list, tuple)):
        return [_elim(t) for t in tensors]
    elif isinstance(tensors, torch.Tensor):
        return _elim(tensors)
    else:
        raise ValueError("Input must be a tensor or list/tuple of tensors.")

def undoIdxDimension(tensors):
    if isinstance(tensors, (list, tuple)):
        return [t[..., 1:] for t in tensors]
    elif isinstance(tensors, torch.Tensor) or isinstance(tensors, np.ndarray):
        return tensors[..., 1:]
    else:
        raise ValueError("Input must be a torch.Tensor/numpy.ndarray or list/tuple of torch.Tensor/numpy.ndarray.")

def buildIdx(idxList: torch.Tensor, device: torch.device=None):
    """
    Builds a data index for random access to a stored tensor indexed by 
    'idxList'. idxList should contain integer elements with values >= 0.

    Args:
        idxList (torch.Tensor): Index list of shape (S,).
        device (torch.device): Device on which 'position' tensor is created 
            (default: None).
    Returns:
        A tensor of sequential positions into associated index values: 
            idx#0 -> 0, idx#1 -> 1, etc.
    """
    if device is None:
        device = idxList.device
    idxList = idxList.to(device=device, dtype=torch.long)

    assert idxList.numel() > 0, "idxList cannot be empty."
    assert (idxList >= 0).all(), "idxList must contain nonnegative integer IDs."
    assert torch.unique(idxList).numel() == idxList.numel(), (
        "idxList contains duplicate IDs; buildIdx assumes one row per ID."
    )

    maxID            = int(idxList.max().item())
    posOfId          = torch.full((maxID+1,), -1, dtype=torch.long, device=device)
    posOfId[idxList] = torch.arange(idxList.numel(), dtype=torch.long, device=device)
    return posOfId

def matPrSpToNumpy(prolongSp, fileName, dtype=np.double):
    """
    Converts a MATLAB dataset into a NumPy ndarray.

    @param prolongSp List of keys corresponding to the prolongation space axes.
    @param fileName Path to the MATLAB file.
    @param dtype Data type for the NumPy array.
    @return Numpy array with the extracted prolongation space data.
    @throws AssertionError If the number of keys does not match the number of fields.
    """
    mat = scipy.io.loadmat(fileName)
    assert len(prolongSp) == len(mat) - 3, "Prolongation space axis count mismatch."
    prAxes = [mat[prAx].astype(dtype) for prAx in prolongSp]
    return np.squeeze(np.stack(prAxes, axis=1), axis=-1)

def undoDistPadding(inpData, dim=0, retEmptyIdx=False):
    """
    Removes slices along a specified dimension that are entirely NaN.

    @param inpData Input tensor.
    @param dim Dimension to check for NaN slices.
    @param retEmptyIdx Whether to return indices of empty slices.
    @return Processed tensor or a tuple (indices, tensor) if `retEmptyIdx` is True.
    """
    nanIdx = torch.isnan(inpData)
    if nanIdx.all():
        return (
            None if not retEmptyIdx 
            else (torch.ones(inpData.shape[dim], dtype=bool), None)
        )
    f = torch.vmap(torch.all, in_dims=dim)
    specIdx = f(nanIdx)
    indices = torch.arange(inpData.shape[dim])[~specIdx].to(inpData.device)
    inpData = torch.index_select(inpData, dim, indices).contiguous()
    return (specIdx, inpData) if retEmptyIdx else inpData

def extrCircReg(spatData, numSpatDim, r):
    """
    Extracts indices for points within a circular region of radius r.

    @param spatData Input array with spatial dimensions.
    @param numSpatDim Number of spatial dimensions.
    @param r Radius of the circle.
    @return Boolean array indicating whether each point lies within the region.
    """
    rSq = np.sum(spatData[..., :numSpatDim]**2, axis=-1)
    return rSq <= r**2

def saveTraValSets(saveFolder, filePrefix, trainData, validData):
    """
    Saves training and validation datasets to files.

    @param saveFolder Directory to save files in.
    @param filePrefix Prefix for file names.
    @param trainData Training data to save.
    @param validData Validation data to save.
    """
    os.makedirs(saveFolder, exist_ok=True)
    np.save(os.path.join(saveFolder, f"{filePrefix}_train.npy"), trainData)
    np.save(os.path.join(saveFolder, f"{filePrefix}_valid.npy"), validData)

def splitValidTrainDS(
    dataset: np.ndarray, 
    ratio: float, 
    filePrefix: str, 
    saveFolder: str, 
    isSave: bool=True, 
    isResetIdx: bool=False
):
    """
    Splits a dataset into training and validation sets.

    @param dataset Input dataset as a tensor or array.
    @param ratio Proportion of validation data.
    @param filePrefix Prefix for saved file names.
    @param saveFolder Directory to save the datasets.
    @param isSave Whether to save the datasets to files.
    @param isResetIdx Whether to reset sample-idx after the split. Assuming that 
        the first dimension of the feature space is sample-idx.
    @return Tuple of training and validation datasets.
    """
    S       = dataset.shape[0]
    valSize = math.floor(S * ratio)

    valSmplIdx            = np.random.choice(S, valSize, replace=False)
    valIdxArr             = np.zeros(S, dtype=bool)
    valIdxArr[valSmplIdx] = True

    trainData = dataset[~valIdxArr]
    validData = dataset[valIdxArr]

    if isResetIdx:
        # Reset the indexing of training dataset
        numSmpl           = trainData.shape[0]
        idxList           = np.arange(0, numSmpl)
        trainData[..., 0] = idxList
        # Reset the indexing of validation dataset
        numSmpl           = validData.shape[0]
        idxList           = np.arange(0, numSmpl)
        validData[..., 0] = idxList

    if isSave:
        saveTraValSets(saveFolder, filePrefix, trainData, validData)

    return trainData, validData

def measureSkewness(data):
    """
    Measures the skewness of a tensor using Pearson's method.

    @param data Input tensor.
    @return Skewness value.
    """
    mean, median, std = (
        torch.mean(data), 
        torch.median(data), 
        torch.std(data, unbiased=True)
    )
    return (3.0 * (mean - median)) / std

def measureOffShellness(eqn: Equation, points: torch.Tensor):
    """
    Monitor how off-shell the current batch is.
    Reports mean and std of the PDE residual ||\\Delta^{(2)}||.

    Args:
    - eqn: The DE system module (callable on points).
    - points: (B, D) tensor of samples in jet space.

    Returns:
    - dict with mean and std of ||\\Delta^{(2)}||.
    """
    # Evaluate the PDE at these points
    (_, res) = eqn(points)
    norms    = torch.norm(res, dim=-1, p=2)  # (B,)
    meanRes  = norms.mean().item()
    stdRes   = norms.std().item()
    return {
        "mean": meanRes,
        "std": stdRes
    }

def generateMesh(smplList):
    if len(smplList) < 2:
        domainMesh = np.asarray(smplList, dtype=np.float64).reshape(-1, 1)
    else:
        domainMesh = list(np.meshgrid(*smplList, indexing='ij'))
        domainMesh = np.stack([coo.flatten() for coo in domainMesh], dtype=np.float64, axis=-1)
    return domainMesh

def extendMesh(mesh, stepSize, N):
    """
    Extends the given mesh by appending N-samples to the left and right
    of each coordinate axis.

    Args:
        mesh (np.ndarray): The original domain mesh of shape (num_points, num_coords).
        stepSize (np.ndarray): A 1D array of step sizes for each coordinate axis.
        N (int): The number of samples to append on both sides of each axis.

    Returns:
        np.ndarray: The extended domain mesh of shape (new_num_points, num_coords).
    """
    _, numCoords = mesh.shape
    extendedMeshes       = []

    for axis in range(numCoords):
        # Extract unique values along the current axis
        uniqueVals = np.unique(mesh[:, axis])

        # Compute new values to extend the domain
        leftExt  = uniqueVals[0]-stepSize[axis]*np.arange(1, N+1)[::-1]
        rightExt = uniqueVals[-1]+stepSize[axis]*np.arange(1, N+1)

        # Concatenate extended values with the original unique values
        extVals = np.concatenate([leftExt, uniqueVals, rightExt])
        # Generate a meshgrid for this axis
        extendedMeshes.append(extVals)
    # Create the extended meshgrid
    extendedMesh = generateMesh(extendedMeshes)
    return extendedMesh

def undoMeshExtension(func, gridShape, N):
    """
    Removes values in 'func' that correspond to the extended parts of the domain.

    Args:
        func (np.ndarray): Array of shape (total_samples_extended, num_funcs) containing 
            computed values (e.g., u, u_x, etc.) for the extended domain.
        gridShape (np.ndarray): 1D array representing the shape of the domain grid 
            before flattening (with extension).
        N (int): Number of extended points on each side of the domain.

    Returns:
        np.ndarray: Filtered 'func' corresponding to the original domain, reshaped to 
            (total_samples_original, num_funcs).
    """
    if N == 0:
        return func.reshape(-1, func.shape[-1])

    numFuncs = func.shape[-1]  # Number of dependent variables (e.g., u, u_x, etc.)
    # Reshape func to match the extended grid shape
    func = func.reshape(list(gridShape) + [numFuncs])
    # Create slices to remove N points from each side of every spatial dimension
    slices = tuple(slice(N, -N) for _ in range(gridShape.size)) + (slice(None),)
    # Apply the slices to filter out the extended parts
    filteredFunc = func[slices]

    # Reshape back to a flat array with shape (total_samples_original, num_funcs)
    return filteredFunc.reshape(-1, numFuncs)

def findIntr(setA: torch.Tensor, setB: torch.Tensor):
    """
    Finds the intersection of two 1D tensors.

    @param setA First tensor.
    @param setB Second tensor.
    @return Tensor containing intersection elements.
    """
    combined = torch.cat((setA.unique(), setB.unique()))
    uniques, counts = combined.unique(return_counts=True)
    return uniques[counts > 1]

def findSymDiff(setA, setB):
    """
    Finds the symmetric difference between two 1D tensors.

    @param setA First tensor.
    @param setB Second tensor.
    @return Tensor containing elements in one set but not both.
    """
    combined = torch.cat((setA.unique(), setB.unique()))
    uniques, counts = combined.unique(return_counts=True)
    return uniques[counts == 1]

def makeMatrixIdxBroad(rIdx, cIdx):
    """
    Broadcasts row and column indices for matrix-like indexing.

    @param rIdx Row indices.
    @param cIdx Column indices.
    @return Tuple of broadcasted row and column indices.
    """
    rIdx, cIdx = rIdx.unsqueeze(-1), cIdx.unsqueeze(0)
    return (
        rIdx.repeat(1, cIdx.shape[-1]).flatten(), 
        cIdx.repeat(rIdx.shape[0], 1).flatten()
    )

def maskedMean(x: torch.Tensor, dim: int=-1, excVal: float=0., missingVal: float=0.):
    mask   = (x != excVal).float()   # 1.0 where non-zero, 0.0 where zero
    count  = mask.sum(dim=dim)       # count of non-zero entries
    summed = (x * mask).sum(dim=dim) # sum of non-zero entries only
    mean   = torch.where(
        count > 0,
        summed / count,
        torch.full_like(summed, missingVal)
    )
    return mean

def createTensorDL(
    tensorData: Union[torch.Tensor, List, Tuple], 
    batchSize: int, 
    dropLast: bool=False, 
    shuffle: bool=False
):
    """
    Creates a DataLoader for tensor data.

    @param tensorData Input tensor or tuple of tensors.
    @param batchSize Batch size for DataLoader.
    @param dropLast Whether to drop the last incomplete batch.
    @param shuffle Whether to shuffle the data.
    @return DataLoader instance.
    """
    if isinstance(tensorData, torch.Tensor):
        device  = tensorData.device
        dataset = TensorDataset(*[tensorData]) # Adding "*" to pass it as a list of tensors
    else:
        device  = tensorData[0].device
        dataset = TensorDataset(*tensorData)

    return DataLoader(
        dataset, 
        batch_size=batchSize, 
        shuffle=shuffle, 
        drop_last=dropLast, 
        pin_memory=(device.type == 'cpu')
    )

# ########################################################################### #
# ####################### Generating off-shell sample ####################### #
# ########################################################################### #
PERT_SCHEME_SVD = "pertSchemeSVD"
PERT_SCHEME_RAN = "pertSchemeRan"

def _findPertDirViaSVD(
    points: torch.Tensor, 
    J: torch.Tensor, 
    eqn: Equation, 
    pertEps: float, 
    threshold: float, 
    maxAttempts: int
):
    """
    Vectorized version: Finds perturbation directions v such that J @ v != 0 
    and Delta^{(s)}(z^{(s)}) != 0 for perturbed samples.
    """
    B, _, D = J.shape
    # Batched SVD
    _, S, Vh = torch.linalg.svd(J, full_matrices=False)  # U: (B, E, E), S: (B, E/D), Vh: (B, E, D)
    K        = S.shape[-1]
    # Find valid singular vectors (first with S > threshold)
    mask     = S > threshold # (B, K)
    idxRange = torch.arange(K, device=J.device).unsqueeze(0).expand(B, -1)
    # For each batch, get first valid index (or K if none)
    firstValidIdx = torch.where(mask, idxRange, K)
    selectedIdx   = firstValidIdx.min(dim=1).values
    # Batch indices where SVD succeeded
    svdSuccess = selectedIdx < K  # (B,)
    # Prepare output tensor
    v = torch.zeros(B, D, device=J.device)
    # 1-) SVD-success cases
    if svdSuccess.any():
        batchSucc  = torch.nonzero(svdSuccess, as_tuple=True)[0]
        selIdxSucc = selectedIdx[batchSucc]
        # Use gather to index batch-wise
        VhSucc       = Vh[batchSucc, selIdxSucc]  # (num_succ, D)
        vSucc        = VhSucc / torch.norm(VhSucc, dim=1, keepdim=True)  # Normalize
        v[batchSucc] = vSucc
    # 2-) SVD-fail cases (fallback to random search)
    batchFail = torch.nonzero(~svdSuccess, as_tuple=True)[0]
    if len(batchFail) > 0:
        for attempt in range(maxAttempts):
            # Random directions
            randV           = torch.randn(len(batchFail), D, device=J.device)
            randV           = randV / torch.norm(randV, dim=1, keepdim=True)
            pointsFail      = points[batchFail]  # (num_fail, D)
            perturbedPoints = pointsFail + pertEps * randV  # (num_fail, D)
            # Evaluate PDE residuals
            (_, resVals) = eqn(perturbedPoints)  # (num_fail, E)
            normVals     = torch.norm(resVals, dim=1)  # (num_fail,)
            # Check which are off-shell
            valid = normVals > threshold
            if valid.any():
                # Set valid directions
                validIdx      = torch.nonzero(valid, as_tuple=True)[0]
                vValid        = randV[validIdx]
                batchValid    = batchFail[validIdx]
                v[batchValid] = vValid
                # Mark as success
                svdSuccess[batchValid] = True
                # Update batchFail (remove successes)
                batchFail = batchFail[~valid]
                if len(batchFail) == 0:
                    break  # All succeeded
        # After maxAttempts, check failure
        if len(batchFail) > 0:
            raise RuntimeError(f"Failed to find valid perturb dir in batches {batchFail.tolist()}")
    return v

def _findPertDirViaRan(
    eqn: Equation, 
    points: torch.Tensor, 
    pertEps: float, 
    threshold: float=1e-6, 
    maxAttempts: int=50
):
    B, D      = points.size()
    v         = torch.zeros((B, D), device=points.device)
    batchFail = torch.ones((B, ), device=points.device)
    batchFail = torch.nonzero(batchFail, as_tuple=True)[0] # Initially, all are failed!
    for attempt in range(maxAttempts):
        # Random directions
        randV           = torch.randn(len(batchFail), D, device=points.device)
        randV           = randV / torch.norm(randV, dim=1, keepdim=True)
        pointsFail      = points[batchFail]  # (num_fail, D)
        perturbedPoints = pointsFail + pertEps * randV  # (num_fail, D)
        # Evaluate PDE residuals
        (_, resVals) = eqn(perturbedPoints)  # (num_fail, E)
        normVals     = torch.norm(resVals, dim=1)  # (num_fail,)
        # Check which are off-shell
        valid = normVals > threshold
        if valid.any():
            # Set valid directions
            validIdx      = torch.nonzero(valid, as_tuple=True)[0]
            vValid        = randV[validIdx]
            batchValid    = batchFail[validIdx] # Idx values
            v[batchValid] = vValid
            # Update batchFail (remove successes)
            batchFail = batchFail[~valid]
            if len(batchFail) == 0:
                break  # All succeeded
    if len(batchFail) > 0:
        raise RuntimeError(
            f"Failed to find valid perturbation directions for {len(batchFail)} samples after {maxAttempts} attempts."
        )
    return v

def offShellSample(
    eqn: Equation, 
    points: torch.Tensor, 
    pertEps: float, 
    threshold: float=1e-6, 
    maxAttempts: int=50, 
    pertScheme: str=PERT_SCHEME_RAN
):
    # Apply specified perturbation scheme
    if pertScheme == PERT_SCHEME_SVD:
        J = eqn.jacobian(points)
        v = _findPertDirViaSVD(
            points, 
            J, 
            eqn, 
            pertEps, 
            threshold=threshold, 
            maxAttempts=maxAttempts
        ) # (B, D)
    elif pertScheme == PERT_SCHEME_RAN:
        v = _findPertDirViaRan(
            eqn, 
            points, 
            pertEps, 
            threshold=threshold, 
            maxAttempts=maxAttempts
        )
    else:
        raise ValueError(f"Unknown perturbation scheme: {pertScheme}")

    pointsBar = points + pertEps * v # (B, D)
    # Do not solely trust linearized/SVD criterion
    _, resVals = eqn(pointsBar)
    normVals   = torch.norm(resVals, dim=1)
    bad        = normVals <= threshold
    if bad.any():
        v_bad = _findPertDirViaRan(
            eqn,
            points[bad],
            pertEps,
            threshold=threshold,
            maxAttempts=maxAttempts,
        )
        v[bad] = v_bad
        pointsBar = points + pertEps * v
    # Return perturbed sample
    return pointsBar

def splitIntoOrig_Pert(allDataset: Union[np.ndarray, torch.Tensor], D: int, hasIdxDim: bool=True):
    if hasIdxDim:
        idxData  = allDataset[:, 0]
        origData = allDataset[:, 1:D+1]
        pertData = allDataset[:, D+1:]
    else:
        origData = allDataset[:, 0:D]
        pertData = allDataset[:, D:]

    if hasIdxDim:
        if isinstance(allDataset, torch.Tensor):
            idxData  = idxData.unsqueeze(-1) # (S, 1)
            origData = torch.concatenate([idxData, origData], dim=-1)
            pertData = torch.concatenate([idxData, pertData], dim=-1)
        else:
            idxData  = np.expand_dims(idxData, axis=-1) # (S, 1)
            origData = np.concatenate([idxData, origData], axis=-1)
            pertData = np.concatenate([idxData, pertData], axis=-1)
    return (origData, pertData)

class LocalInterpolator(nn.Module):
    """Simple feedforward neural network for local interpolation."""
    def __init__(self, inputDim, hiddenDim=32):
        super(LocalInterpolator, self).__init__()
        self._net = nn.Sequential(
            nn.Linear(inputDim, hiddenDim),
            nn.ReLU(),
            nn.Linear(hiddenDim, hiddenDim),
            nn.ReLU(),
            nn.Linear(hiddenDim, 1)  # Output dimension: u(x, y, t)
        )

    def forward(self, x):
        return self._net(x)

    @staticmethod
    def pretrainInterpolators(
        dataset, 
        batchSize=32, 
        numEpochs=100, 
        lr=0.01, 
        fileName='local_interpolators.pth'
    ):
        """Trains a separate local interpolator for each batch and saves them."""
        dataloader    = DataLoader(dataset, batch_size=batchSize, shuffle=True)
        interpolators = {}
        for batchIdx, (xBatch, uBatch) in enumerate(dataloader):
            model     = LocalInterpolator(inputDim=xBatch.shape[1])
            optimizer = torch_optim.Adam(model.parameters(), lr=lr)
            criterion = nn.MSELoss()
            # Train the model for this batch
            for epoch in range(numEpochs):
                optimizer.zero_grad()
                uPred = model(xBatch)
                loss = criterion(uPred, uBatch)
                loss.backward()
                optimizer.step()
            # Save model parameters
            interpolators[batchIdx] = model.state_dict()
        # Save all interpolators to a .pth file
        torch.save(interpolators, fileName)
        print("Pretrained interpolators saved.", flush=True)

#################################################
######### Analytic Function Evaluations #########
#################################################
class ZeroFunc(object):

    def __init__(self):
        super(ZeroFunc, self).__init__()

    def __call__(self, inpVec):
        return np.zeros(inpVec.shape[0], dtype=np.float64)

    def __repr__(self):
        return 'zeroFunc'

class Heaviside(object):

    def __init__(self, lims, tol=1e-5):
        '''
        Args:
            lims: 2xK (lower and upper limits respectively)
        '''
        super(Heaviside, self).__init__()
        self._lims = lims
        self._tol  = tol

    def __call__(self, inpVec):
        '''
        Args:
            inpVec: NxK
        '''
        out       = np.zeros(inpVec.shape[0], dtype=np.float64)
        condLoLim = np.all(inpVec-self._lims[0, ...] > self._tol, axis=-1) # N
        condUpLim = np.all(inpVec-self._lims[1, ...] < -self._tol, axis=-1) # N
        trueIdx   = np.logical_and(condLoLim, condUpLim)
        if np.any(trueIdx):
            out[trueIdx] = 1.0
        return out

    def __repr__(self):
        return 'heaviside'

class MVN(Heaviside):

    def __init__(self, lims, meanVec, covVec, tol=1e-5):
        super(MVN, self).__init__(lims, tol=tol)
        self._rv = multivariate_normal(
            meanVec, 
            covVec
        )

    def __call__(self, inpVec):
        '''
        Args:
            inpVec: BxP
        '''
        return (
            super(MVN, self).__call__(inpVec)*
            self._rv.pdf(inpVec)
        )

    def __repr__(self):
        return 'mvn'
