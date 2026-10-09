from typing import List, Tuple
import numpy as np
import math
import re

class JetSpace(object):
    """
    A class representing a jet space, providing facilities for managing coordinates, 
    partial derivative relationships, and prolongation to higher orders.

    Attributes:
        _domainVars (List[str]): The independent variables.
        _numInd (int): Number of independent variables.
        _order (int): The order of the differential equation system.
        _numCoords (np.ndarray): Number of coordinates at each order of the jet space.
        _prolongSp (List[str]): String representation of the jet space coordinates.
        _prSpCntRep (List[List[int]]): Counter representation of the jet space 
            coordinates.
        _parRelIdx (List[List[int]]): Indices into the vector of jet coordinates 
            for partial derivatives of each dependent variable.
        _D (int): Dimension of the jet space.
    @note TODO: Change it to operate on multiple dependent coordinates. Also note that, 
        the counter-representation should be independent of how many dependent variables 
        there are, b/c the non-decreasing pd-idx 'J' into the domain variables are the 
        exact same, regardless of their dependent variable index 'alpha'. Therefore, its 
        implementation for one-dependent-variable case is valid across N-dependent-variable 
        situations, where N > 1. In fact, utilize "_generatePrSpRep" and append just 'alpha' 
        dependent-variable idx to string-representation!
    """

    def __init__(self, domainVars: List[str], order: int):
        """
        Initializes the JetSpace object.

        Args:
            domainVars (List[str]): List of independent variable names.
            order (int): Order of the jet space.
        """
        assert order >= 0, \
        (
            "Order cannot be less than 0!"
        )
        self._domainVars = domainVars
        self._numInd     = len(self._domainVars)
        self._order      = order
        self._numCoords  = self._computeNumCoords()
        (
            self._prolongSp, 
            self._prSpCntRep
        )               = self._generatePrSpRep()
        self._parRelIdx = self._findParRelIdx()
        self._D         = np.sum(self._numCoords)
        self._BSD       = self._numInd+1 # Dimension of the base space

    def _computeNumCoords(self) -> np.ndarray:
        """
        Computes the number of coordinates at each order of the jet space.

        Returns:
            np.ndarray: Array of numbers representing the count of coordinates 
                        at each order.
        """
        numCoords = [self._numInd, 1]  # Independent vars and one dependent var (u)
        for o in range(self._order):
            numCoords.append(math.comb(self._numInd + o, o + 1))
        return np.array(numCoords, dtype=int)

    def _generatePrSpRep(self) -> Tuple[List[str], List[List[int]]]:
        """
        Generates string and counter representations of jet space coordinates.

        Returns:
            Tuple[List[str], List[List[int]]]: 
                - String representation of jet space coordinates.
                - Counter representation of jet space coordinates.
        """
        prolongSp = ["pU"]
        prSpCntRep = [None]
        if self._order < 1:
            return prolongSp, prSpCntRep
        for i in range(self._order):
            counter = np.zeros(i + 1, dtype=int)
            while counter[0] < self._numInd:
                indices = list(counter)
                pattern = "".join(self._domainVars[idx] for idx in indices)
                prSpCntRep.append(counter.tolist())
                prolongSp.append(f"pU{pattern}")
                counter[i] += 1
                for k in range(i, 0, -1):
                    if counter[k] == self._numInd:
                        counter[k] = 0
                        counter[k - 1] += 1
                for k in range(1, i + 1):
                    counter[k] = max(counter[k], counter[k - 1])

        for idx, dv in enumerate(self._domainVars):
            prolongSp.insert(idx, f"p{dv.upper()}")
        return prolongSp, prSpCntRep

    def _findParRelIdx(self) -> List[List[int]]:
        """
        Generates indices for partial derivative relationships, e.g.
            u   ----> (u_x, u_y, u_t)
            u_x ----> (u_{xx}, u_{xy}, u_{xt})
            u_y ----> (u_{xy}, u_{yy}, u_{yt})
            ...
        Returns:
            List[List[int]]: List of indices for partial derivatives.
        """
        if self._order < 1:
            return None
        parRelIdx = list(range(self._numCoords[0] + 1, 2 * self._numCoords[0] + 1))
        stIdx = self._numCoords[0] + 1
        for o in range(1, self._order):
            enIdx = stIdx + self._numCoords[o + 1]
            nextOrdEls = list(enumerate(
                self._prolongSp[enIdx:enIdx + self._numCoords[o + 2]], 
                start=enIdx
            ))
            for elem in self._prolongSp[stIdx:enIdx]:
                regex = ".*" + ".*".join(elem[-o:]) + ".*"
                pattern = re.compile(regex)
                relIdx = [idx for idx, val in nextOrdEls if pattern.match(val)]
                parRelIdx.extend(relIdx)
            stIdx = enIdx
        return parRelIdx

    def prolong(self):
        """
        Prolongs the jet space representation to the next order.

        Updates the attributes to reflect the new order and regenerates 
        the prolongation space representations and relationships.
        """
        self._order    += 1
        self._numCoords = self._computeNumCoords()
        (
            self._prolongSp, 
            self._prSpCntRep
        )               = self._generatePrSpRep()
        self._parRelIdx = self._findParRelIdx()
        self._D         = np.sum(self._numCoords)

    def findIdx(self, jetSpaceRep: List[str]):
        return [self._prolongSp.index(i) for i in jetSpaceRep]

    @property
    def domainVars(self) -> List[str]:
        """
        Returns:
            List[str]: Independent variable names.
        """
        return self._domainVars

    @property
    def order(self) -> int:
        """
        Returns:
            int: Order of the jet space.
        """
        return self._order

    @property
    def numInd(self) -> int:
        """
        Returns:
            int: Number of independent variables.
        """
        return self._numInd

    @property
    def numDep(self) -> int:
        """
        Returns int: Number of dependent variables.
        """
        return 1

    @property
    def numCoords(self) -> np.ndarray:
        """
        Returns:
            np.ndarray: Array representing the number of coordinates at each order.
        """
        return self._numCoords

    @property
    def D(self) -> int:
        """
        Returns:
            int: Dimension of the jet space
        """
        return self._D

    @property
    def BSD(self) -> int:
        """
        Returns:
            int: Dimension of the base space (fiber bundle E)
        """
        return self._BSD

    @property
    def prolongSp(self) -> List[str]:
        """
        Returns:
            List[str]: String representation of the jet space coordinates.
        """
        return self._prolongSp

    @property
    def prSpCntRep(self) -> List[List[int]]:
        """
        Counter representation for the dependent-jet block only.
        Example:
          u     -> None
          u_x   -> [0]
          u_y   -> [1]
          u_t   -> [2]
          u_xx  -> [0,0]
          ...
        """
        return self._prSpCntRep

    @property
    def parRelIdx(self) -> List[List[int]]:
        """
        Returns:
            List[List[int]]: Partial derivative relationships by indices.
        """
        return self._parRelIdx

    @property
    def depJetIdx(self) -> list[int]:
        """
        Indices of dependent-variable jet coordinates:
          [u, u_xi, u_xixj, ...]
        For one dependent variable, this is simply the block after the
        independent coordinates.
        """
        return list(range(self._numInd, self._D))

    @property
    def depJetNames(self) -> list[str]:
        return self._prolongSp[self._numInd:]
