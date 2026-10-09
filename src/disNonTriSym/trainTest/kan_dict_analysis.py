"""
@file kan_dict_analysis.py
@brief Shared fixed-dictionary determining/additive/characteristic analysis.
@note No optimizer, novelty restriction, training, initialization or RNG draws.
"""
import torch

# The production scientific rank policy, shared with preflight.
KAN_ROW_CHUNK_SIZE = 512
KAN_NULL_REL_TOL_F = 1e-10
KAN_NULL_REL_TOL_A = 1e-8


class KANDictAnalysis(object):
    """@brief Analyze one coefficient-linear generator on fixed on-shell anchors.

    Dense matrices and coefficient bases live only in this temporary analysis.
    Equation metadata owns mathematical linearity and original differential order.
    """

    def __init__(
        self, 
        eqn, 
        module, 
        anchors, 
        rowChunkSize=KAN_ROW_CHUNK_SIZE, 
        nullRelTolF=KAN_NULL_REL_TOL_F, 
        nullRelTolA=KAN_NULL_REL_TOL_A,
        anchorChunkSize=None,
        retainBF=True,
        operatorDevice=None
    ):
        """
        @brief Store inputs without evaluation, sampling or parameter mutation.
        @param anchors Fixed on-shell jet tensor; its gradient state is preserved.
        @param module Real coefficient-linear SymmetryGenerator.
        @param eqn Authoritative equation and mathematical metadata.
        @param rowChunkSize Existing response VJP row chunk size.
        @param nullRelTolF Determining-kernel cutoff.
        @param nullRelTolA Additive split and characteristic-rank cutoff.
        @param anchorChunkSize Optional bounded sample count; None preserves discovery.
        @param retainBF Retain the full prolonged response (required by discovery).
        @param operatorDevice Detached operator/linear-algebra device; None preserves input device.
        """
        if anchorChunkSize is not None and (type(anchorChunkSize) is not int or anchorChunkSize < 1):
            raise ValueError("anchorChunkSize must be a positive integer or None.")
        self._anchorChunkSize = anchorChunkSize
        self._retainBF        = retainBF
        self._operatorDevice  = None if operatorDevice is None else torch.device(operatorDevice)
        self._kanBFShape      = None
        self._eqn             = eqn
        self._module          = module
        self.anchors          = anchors
        self._kanRowChunkSize = rowChunkSize
        self._kanNullRelTolF  = nullRelTolF
        self._kanNullRelTolA  = nullRelTolA
        for name in (
            "BF", "LF", "BQ", "NF", "NAdd", "NInt", "SVF", "SVA",
            "SVQFull", "SVQAdd", "SVQInt", "CAddShape", "CAddNFShape"
        ):
            setattr(self, "_kan" + name, None)
        for name in (
            "RankF", "RankA", "RankQFull", "RankQAdd", "RankQInt", 
            "DimNF", "DimNAdd", "DimNInt"
        ):
            setattr(self, "_kan" + name, -1)

    def _currentModule(self):
        """
        @return The temporary or discovery generator being analyzed.
        """
        return self._module

    def _detOrder(self):
        """
        @return Original equation order, following production convention.
        """
        return getattr(self._eqn, "originalJS", self._eqn.jetSpace).order

    @staticmethod
    @torch.no_grad()
    def _svdFull(A: torch.Tensor):
        """
        Robust SVD wrapper for debugging/finite-basis construction.

        CUDA SVD may occasionally warn/fallback for ill-conditioned matrices.
        Since these matrices are built only occasionally, CPU SVD is safer for now.
        """
        dev   = A.device
        dtype = A.dtype

        A_cpu = A.detach().cpu()
        U, S, Vh = torch.linalg.svd(A_cpu, full_matrices=True)

        return (
            U.to(device=dev, dtype=dtype),
            S.to(device=dev, dtype=dtype),
            Vh.to(device=dev, dtype=dtype),
        )

    @staticmethod
    @torch.no_grad()
    def _nullBasis(A: torch.Tensor, relTol: float = 1e-8):
        _, S, Vh = KANDictAnalysis._svdFull(A)

        if S.numel() < 1:
            return (
                torch.eye(A.shape[1], device=A.device, dtype=A.dtype),
                S,
                0,
            )

        relS = S / S.max().clamp_min(1e-12)
        rank = int((relS > relTol).sum().item())

        Z = Vh[rank:, :].T.contiguous()
        return Z, S, rank

    @staticmethod
    @torch.no_grad()
    def _kernelAndComplement(A: torch.Tensor, relTol: float = 1e-8):
        """
        Split the domain of A into ker(A) and its Euclidean orthogonal complement.

        If A has n columns, the returned matrices Z_ker and Z_cmp have n rows and
        satisfy

            R^n = Im(Z_ker) \\oplus Im(Z_cmp),
            Im(Z_ker) = ker(A).

        The complement is the row-space of A, represented by the right singular
        vectors associated with nonzero singular values.  For tall matrices a
        reduced SVD already contains all n right singular vectors; for wide
        matrices full_matrices=True is required to recover the complete kernel.
        """
        n = A.shape[1]
        if n < 1:
            empty = A.new_empty((0, 0))
            return empty, empty, A.new_empty((0,)), 0

        if A.shape[0] < 1:
            eye = torch.eye(n, device=A.device, dtype=A.dtype)
            return eye, eye[:, 0:0], A.new_empty((0,)), 0

        dev   = A.device
        dtype = A.dtype
        A_cpu = A.detach().cpu()

        needFull = A_cpu.shape[0] < A_cpu.shape[1]
        _, S, Vh = torch.linalg.svd(A_cpu, full_matrices=needFull)

        S  = S.to(device=dev, dtype=dtype)
        Vh = Vh.to(device=dev, dtype=dtype)

        if S.numel() < 1:
            rank = 0
        else:
            relS = S / S.max().clamp_min(1e-12)
            rank = int((relS > relTol).sum().item())

        Z_cmp = Vh[:rank, :].T.contiguous()
        Z_ker = Vh[rank:, :].T.contiguous()
        return Z_ker, Z_cmp, S, rank

    @staticmethod
    @torch.no_grad()
    def _responseRank(A: torch.Tensor, relTol: float = 1e-8):
        """
        @return singular values and numerical rank without constructing U or V.
        """
        if A.numel() < 1 or A.shape[1] < 1:
            return A.new_empty((0,)), 0

        S = torch.linalg.svdvals(A.detach().cpu()).to(
            device=A.device,
            dtype=A.dtype
        )
        if S.numel() < 1:
            return S, 0

        relS = S / S.max().clamp_min(1e-12)
        rank = int((relS > relTol).sum().item())
        return S, rank

    @staticmethod
    @torch.no_grad()
    def _orthColumns(A: torch.Tensor, relTol: float = 1e-10):
        """
        Important: do NOT use full SVD here.  For tall-skinny matrices such as
        Y_old,E with shape (A*BSD, G-1), full SVD would allocate a huge
        (A*BSD) x (A*BSD) U matrix.

        @return an orthonormal basis for the column space of A.
        """
        if A.numel() < 1 or A.shape[1] < 1:
            S = torch.empty((0,), device=A.device, dtype=A.dtype)
            return A[:, 0:0], S, 0

        # Reduced QR is cheap for tall-skinny matrices.
        Q, R = torch.linalg.qr(A, mode="reduced")

        # Rank is determined from the small R matrix.
        S = torch.linalg.svdvals(R.detach().cpu()).to(device=A.device, dtype=A.dtype)

        if S.numel() < 1:
            return A[:, 0:0], S, 0

        relS = S / S.max().clamp_min(1e-12)
        rank = int((relS > relTol).sum().item())

        if rank < 1:
            return A[:, 0:0], S, 0

        return Q[:, :rank].contiguous(), S, rank

    @staticmethod
    def _rankAtTols(S: torch.Tensor):
        if S is None or S.numel() < 1:
            return {}
        rel = S / S.max().clamp_min(1e-12)
        return {
            "1e-4": int((rel > 1e-4).sum().item()),
            "1e-6": int((rel > 1e-6).sum().item()),
            "1e-8": int((rel > 1e-8).sum().item()),
            "1e-10": int((rel > 1e-10).sum().item()),
            "1e-12": int((rel > 1e-12).sum().item())
        }

    def _buildRawResponseOperators(self):
        """
        @brief Assemble detached operators in fixed-anchor order, with optional streaming.
        @note Default single-block storage/device preserves ordinary discovery behavior.
        Graphs live only inside responseMatrix for one local sample block.
        """
        count     = self.anchors.shape[0]
        chunkSize = self._anchorChunkSize if self._anchorChunkSize is not None else count
        if count < 1:
            raise ValueError("KANDict operator construction requires at least one anchor.")
        if type(chunkSize) is not int or chunkSize < 1:
            raise ValueError("anchorChunkSize must be a positive integer or None.")

        # Discover dimensions from the first block before allocating destinations.
        stop       = min(chunkSize, count)
        local      = self.anchors[:stop].detach().clone()
        bf, lf, bq = self._responseOperatorBlock(local)
        device     = self._operatorDevice or lf.device
        d, e, q    = bf.shape[0] // stop, lf.shape[0] // stop, bq.shape[0] // stop
        self._kanBFShape = (count*d, bf.shape[1])
        if chunkSize >= count:
            # No concatenation or extra allocation on the unchanged discovery path.
            self._kanBF = bf.to(device) if self._retainBF else None
            self._kanLF, self._kanBQ = lf.to(device), bq.to(device)
            self._currentModule().invalidateLastEval()
            del bf, lf, bq, local # Enforce gc to intervene 
            return

        # More than one chunk case
        self._kanLF = torch.empty((count*e, lf.shape[1]), dtype=lf.dtype, device=device)
        self._kanBQ = torch.empty((count*q, bq.shape[1]), dtype=bq.dtype, device=device)
        self._kanBF = (
            torch.empty(self._kanBFShape, dtype=bf.dtype, device=device)
            if self._retainBF else None
        )
        self._kanLF[:stop*e].copy_(lf)
        self._kanBQ[:stop*q].copy_(bq)
        if self._retainBF:
            self._kanBF[:stop*d].copy_(bf)
        self._currentModule().invalidateLastEval()
        del bf, lf, bq, local

        for start in range(stop, count, chunkSize):
            stop       = min(start + chunkSize, count)
            local      = self.anchors[start:stop].detach().clone()
            bf, lf, bq = self._responseOperatorBlock(local)
            self._kanLF[start*e:stop*e].copy_(lf)
            self._kanBQ[start*q:stop*q].copy_(bq)
            if self._retainBF:
                self._kanBF[start*d:stop*d].copy_(bf)
            # Invalidate model caches as well as dropping every block-local reference.
            self._currentModule().invalidateLastEval()
            del bf, lf, bq, local

    def _responseOperatorBlock(self, S_F):
        """
        @brief Build identical F/Q operators for one differentiable anchor block.
        @return Detached (B_F, L_F, B_Q) in original anchor/coefficient order.
        @note Uses autograd; stored anchors and model coefficients are unchanged.
        """
        module   = self._currentModule()
        detOrder = self._detOrder()

        # ---------------------- Infinitesimal-symmetry side ----------------------
        A_F = self._eqn.jacobian(S_F, createGraph=False).detach() # (A, E, D_s)

        B_F = module.responseMatrix(
            S_F,
            evalOrder=detOrder,
            rowChunkSize=self._kanRowChunkSize,
            isDetach=True
        ).detach() # (A*D_s, N)

        numAnchF, _, dimJet = A_F.shape
        numCoeff = B_F.shape[1]
        assert B_F.shape[0] == numAnchF * dimJet, \
        (
            "B_F row count does not match equation Jacobian shape: "
            f"B_F.shape={tuple(B_F.shape)}, A_F.shape={tuple(A_F.shape)}."
        )

        B_F_3 = B_F.view(numAnchF, dimJet, numCoeff)
        L_F   = torch.einsum("bed,bdn->ben", A_F, B_F_3).reshape(-1, numCoeff)


        # Characteristic-response operator on the same on-shell anchors.
        # Every column of B_base is the sampled base-field response associated
        # with one fixed-dictionary coefficient direction.  For each such
        # column, apply Q_v = phi - u_i xi^i to its (xi, phi) blocks.  The result
        # is B_Q, whose columns are the corresponding characteristic responses.
        P    = self._eqn.jetSpace.numInd
        Q    = self._eqn.jetSpace.numDep
        BSD  = self._eqn.jetSpace.BSD
        stDu = P + Q
        enDu = stDu + Q * P
        if enDu > S_F.shape[1]:
            raise RuntimeError(
                "Infinitesimal-symmetry anchors do not contain first-derivative "
                "coordinates required to construct the characteristic operator."
            )

        B_base = B_F_3[:, :BSD, :]                 # (A_F, BSD, N)
        B_xi   = B_base[:, :P, :]                  # (A_F, P, N)
        B_phi  = B_base[:, P:P+Q, :]               # (A_F, Q, N)
        du_dx  = S_F[:, stDu:enDu].reshape(-1, Q, P)  # (A_F, Q, P)
        B_Q    = B_phi - torch.einsum("bqp,bpn->bqn", du_dx, B_xi)

        return B_F, L_F.detach(), B_Q.reshape(-1, numCoeff).detach()


    def _buildNF(self):
        """
        @brief Build the determining kernel, including valid empty spaces.
        """
        self._kanNF, self._kanSVF, self._kanRankF = KANDictAnalysis._nullBasis(
            self._kanLF, 
            relTol=self._kanNullRelTolF
        )
        self._kanDimNF = int(self._kanNF.shape[1])

    def _buildAdditiveFreeBasis(self):
        """
        Extract the represented additive solution sector from N_F and choose
        coefficient-orthogonal representatives of the corresponding vector-space
        quotient.

        Write a represented point field as

            v_a(x,u) = xi_a(x,u) . d_x + phi_a(x,u) . d_u.

        It belongs to the purely vertical, u-independent sector exactly when

            xi_a(x,u)      = 0,
            d_u phi_a(x,u) = 0.

        These are precisely the two components of the manuscript operator

            T_nadd[v] = (xi, vec(d_u phi)).

        The sampled response of xi and the exact autograd derivatives of phi
        with respect to u are stacked over the on-shell anchors to form C_nonadd.
        No projectability, PFA, or affine-in-u assumption is required by this
        structural test itself.

        To control memory, the graph-retaining response matrix is constructed on
        anchor chunks. For each chunk, responseMatrix(...) supplies B(z) in

            v_a(z) = B(z) a,

        and the vertical rows of B(z) are differentiated with respect to u to
        obtain the coefficient response of d_u phi. The same response matrix
        directly supplies the xi block.

        Inside the sampled determining nullspace N_F,

            ker(C_nonadd N_F)

        consists of sampled-admitted pure additive fields. For a linear
        homogeneous or inhomogeneous DE, their vertical coefficients represent
        solutions of the associated homogeneous equation at the chosen
        dictionary level and anchors.

        The first isomorphism theorem for vector spaces gives

            Im(N_F) / Im(N_add) ~= Im(C_nonadd N_F),

        hence rank(C_nonadd N_F) is the dimension of the sampled represented
        vector-space quotient by the additive sector, not a geometric rank or an
        unrestricted completeness result. The right-singular-vector complement
        of the kernel supplies N_int; this removes the additive component from
        each coefficient representative without imposing phi(x,0)=0 on the
        original model architecture.
        """
        if self._kanNF is None:
            raise RuntimeError("N_F has not been built yet.")

        module = self._currentModule()

        if not self._eqn.isLinear:
            self._kanNAdd    = self._kanNF[:, 0:0]
            self._kanNInt    = self._kanNF
            self._kanRankA   = -1
            self._kanDimNAdd = 0
            self._kanDimNInt = int(self._kanNF.shape[1])
            self._kanSVA     = None
            return

        P   = self._eqn.jetSpace.numInd
        Q   = self._eqn.jetSpace.numDep
        BSD = self._eqn.jetSpace.BSD

        S_A      = self.anchors[:, :BSD]
        numAnch  = S_A.shape[0]
        numCoeff = self._kanNF.shape[0]

        # Keep the higher-order graph local to a modest anchor chunk. The
        # coefficient VJP is also chunked so that differentiating d_u phi does
        # not create a large batched backward graph.
        duAnchorChunkSize = min(128, numAnch, self._anchorChunkSize or numAnch)
        duCoeffChunkSize  = min(64, numCoeff)
        graphRowChunkSize = min(self._kanRowChunkSize, 64)

        xiBlocks     = []
        dPhiDuBlocks = []

        for stAnch in range(0, numAnch, duAnchorChunkSize):
            enAnch = min(stAnch + duAnchorChunkSize, numAnch)
            chAnch = enAnch - stAnch

            S_D = S_A[stAnch:enAnch].detach().clone().requires_grad_(True)

            # Zeroth-order coefficient response at the actual generic anchors.
            # The same B_A supplies xi directly and, through d_u B_A, the
            # response of d_u phi.
            B_A = module.responseMatrix(
                S_D,
                evalOrder=0,
                rowChunkSize=graphRowChunkSize,
                createGraph=True,
                isDetach=False
            ).view(chAnch, BSD, numCoeff)

            # --------------------------------------------------------------
            # First block of T_nadd:
            #
            #     xi(x,u) = 0.
            #
            # No u=0 specialization and no d_u xi block are needed.
            # --------------------------------------------------------------
            xiBlocks.append(
                B_A[:, :P, :].reshape(-1, numCoeff).detach().to(
                    device=self._operatorDevice or B_A.device
                )
            )

            # --------------------------------------------------------------
            # Second block of T_nadd:
            #
            #     d phi^alpha / d u^beta = 0.
            #
            # B_dPhiDu[a, alpha, beta, n]
            #     = d B_phi[a, alpha, n] / d u^beta.
            # --------------------------------------------------------------
            B_dPhiDu = B_A.new_zeros((chAnch, Q, Q, numCoeff))

            B_phi = B_A[:, P:P+Q, :]

            for alpha in range(Q):
                for stCoeff in range(0, numCoeff, duCoeffChunkSize):
                    enCoeff = min(stCoeff + duCoeffChunkSize, numCoeff)
                    chCoeff = enCoeff - stCoeff

                    # responseMatrix(evalOrder=0) acts pointwise in the anchor
                    # dimension. Therefore summing over anchors before the VJP
                    # still yields the required samplewise diagonal derivatives.
                    out = B_phi[:, alpha, stCoeff:enCoeff].sum(dim=0)

                    if out.requires_grad:
                        isLast = (alpha == Q - 1 and enCoeff == numCoeff)

                        grad = torch.autograd.grad(
                            outputs=out,
                            inputs=S_D,
                            grad_outputs=torch.eye(
                                chCoeff,
                                device=out.device,
                                dtype=out.dtype
                            ),
                            retain_graph=not isLast,
                            create_graph=False,
                            allow_unused=True,
                            is_grads_batched=True,
                            materialize_grads=True
                        )[0]

                        # grad:
                        #
                        #     (chCoeff, chAnch, BSD)
                        #
                        # Retain only derivatives with respect to u:
                        #
                        #     -> (chAnch, Q, chCoeff).
                        duChunk = grad[:, :, P:P+Q].permute(1, 2, 0)

                    else:
                        duChunk = B_A.new_zeros((chAnch, Q, chCoeff))

                    B_dPhiDu[:, alpha, :, stCoeff:enCoeff] = duChunk.detach()

            dPhiDuBlocks.append(B_dPhiDu.reshape(-1, numCoeff).detach().to(
                device=self._operatorDevice or B_A.device))

            # out holds a graph; release it before evaluating the next sample block.
            del out, duChunk
            if "grad" in locals():
                del grad
            module.invalidateLastEval()
            del B_phi, B_dPhiDu, B_A, S_D

        # --------------------------------------------------------------
        # Assemble
        #
        #     C_nonadd =
        #
        #         [ xi(x,u) ]
        #         [ d_u phi ].
        # --------------------------------------------------------------
        B_xi     = torch.cat(xiBlocks, dim=0)
        B_dPhiDu = torch.cat(dPhiDuBlocks, dim=0)

        C_nonadd = torch.cat(
            [
                B_xi,
                B_dPhiDu
            ],
            dim=0
        ).contiguous()

        expectedShape = (numAnch * (P + Q * Q), numCoeff)

        if tuple(C_nonadd.shape) != expectedShape:
            raise RuntimeError(
                "T_nadd response-matrix shape mismatch: "
                f"expected {expectedShape}, "
                f"got {tuple(C_nonadd.shape)}."
            )

        C_NF = C_nonadd @ self._kanNF

        self._kanCAddShape   = tuple(C_nonadd.shape)
        self._kanCAddNFShape = tuple(C_NF.shape)

        Z_add, Z_int, S_Aop, rankA = (
            KANDictAnalysis._kernelAndComplement(
                C_NF,
                relTol=self._kanNullRelTolA
            )
        )

        N_add = self._kanNF @ Z_add
        N_int = self._kanNF @ Z_int

        self._kanNAdd    = N_add.detach()
        self._kanNInt    = N_int.detach()
        self._kanSVA     = S_Aop.detach()
        self._kanRankA   = rankA
        self._kanDimNAdd = int(N_add.shape[1])
        self._kanDimNInt = int(N_int.shape[1])

    def _buildCharacteristicDiagnostics(self):
        """
        @brief Rank Q responses on full, additive and non-additive spaces.
        """
        # Response-level diagnostics. Coefficient nullities can be inflated by
        # dictionary redundancies, whereas rank(B_Q N_*) counts visible on-shell
        # characteristic directions.
        if self._kanBQ is not None:
            self._kanSVQFull, self._kanRankQFull = (
                KANDictAnalysis._responseRank(
                    self._kanBQ @ self._kanNF,
                    relTol=self._kanNullRelTolA
                )
            )

            self._kanSVQAdd, self._kanRankQAdd = (
                KANDictAnalysis._responseRank(
                    self._kanBQ @ self._kanNAdd,
                    relTol=self._kanNullRelTolA
                )
            )

            self._kanSVQInt, self._kanRankQInt = (
                KANDictAnalysis._responseRank(
                    self._kanBQ @ self._kanNInt,
                    relTol=self._kanNullRelTolA
                )
            )

    def analyze(self, phaseCallback=None):
        """
        @brief Build determining/additive spaces and Q rank on fixed anchors.
        @return This temporary analysis, including valid zero-dimensional spaces.
        @param phaseCallback Optional compact instrumentation after operators and analysis.
        @note Does not initialize coefficients or retain training state.
        """
        self._buildRawResponseOperators()
        for matrix in (self._kanBF, self._kanLF, self._kanBQ):
            if matrix is not None and not torch.isfinite(matrix).all():
                raise ValueError("Nonfinite KANDict response/determining operator.")
        if phaseCallback is not None:
            phaseCallback("operators")
        self._buildNF()
        self._buildAdditiveFreeBasis()
        self._buildCharacteristicDiagnostics()
        if phaseCallback is not None:
            phaseCallback("analysis")
        return self

    def diagnostics(self):
        """
        @return Compact Python values; no matrices, tensors or graphs retained.
        """
        spectra = {"F": self._kanSVF, "A": self._kanSVA, "QInt": self._kanSVQInt}
        cutoff  = {
            "F": self._kanNullRelTolF, 
            "A": self._kanNullRelTolA, 
            "QInt": self._kanNullRelTolA
        }
        boundaries = {}
        for name, spectrum in spectra.items():
            if spectrum is None or spectrum.numel() == 0:
                boundaries[name] = {"smallestAccepted": None, "largestRejected": None}
                continue
            if not torch.isfinite(spectrum).all():
                raise ValueError("Nonfinite KANDict singular values.")
            rel                = spectrum / spectrum.max().clamp_min(1e-12)
            accepted, rejected = rel[rel > cutoff[name]], rel[rel <= cutoff[name]]
            boundaries[name]   = {
                "smallestAccepted": float(accepted.min()) if accepted.numel() else None,
                "largestRejected": float(rejected.max()) if rejected.numel() else None
            }
        return {
            "shapes": {
                "BF": self._kanBFShape,
                "LF": tuple(self._kanLF.shape),
                "BQ": tuple(self._kanBQ.shape), 
                "CNonadd": self._kanCAddShape,
                "CNonaddNF": self._kanCAddNFShape,
                "BQInt": (self._kanBQ.shape[0], self._kanDimNInt)
            },
            "dimNF": self._kanDimNF, 
            "dimNAdd": self._kanDimNAdd,
            "dimNInt": self._kanDimNInt, 
            "rankF": self._kanRankF,
            "rankA": self._kanRankA, 
            "rankQInt": self._kanRankQInt,
            "rankAtTols": {name: self._rankAtTols(s) for name, s in spectra.items()},
            "cutoffBoundaries": boundaries
        }
