import sys
import warnings
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from disNonTriSym.model.torch_kan.kan_logger import KANLogger


class CoordTransform(nn.Module):
    """
    Maps R -> (-B, B) by   y = B * tanh(alpha * (x - shift)).
    Invertible everywhere, vmap-safe, no saturation issues.
    """
    def __init__(self, in_features, B=1.0, min_alpha=1e-3, max_alpha=1.5):
        super().__init__()
        self.in_features = in_features
        self.B = float(B)

        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        
        # Learnable center shift
        self.shift = nn.Parameter(torch.zeros(in_features))
        # Learnable alpha (using sigmoid to force bounds)
        self.alpha_raw = nn.Parameter(torch.zeros(in_features))

    @property
    def alpha(self):
        t = torch.sigmoid(self.alpha_raw)
        return self.min_alpha + t * (self.max_alpha - self.min_alpha)

    def forward(self, x):
        """
        y = B * tanh(alpha * (x - shift))
        """
        a = self.alpha.unsqueeze(0)              # (1, D)
        c = self.shift.unsqueeze(0)              # (1, D)
        z = a * (x - c)
        return self.B * torch.tanh(z)

    def inverse(self, y):
        """
        x = shift + (1/alpha) * atanh(y/B)
        """
        a   = self.alpha.unsqueeze(0)
        c   = self.shift.unsqueeze(0)
        eps = 1e-12 if y.dtype in (torch.float64,) else 1e-6
        u   = torch.clamp(y / self.B, -1.0 + eps, 1.0 - eps)
        return c + torch.atanh(u) / a
    
    @torch.no_grad()
    def init_alpha_raw(self, alpha_desired=1.2):
        s = torch.tensor(
            (alpha_desired - self.min_alpha) / (self.max_alpha - self.min_alpha), 
            device=self.alpha_raw.device, 
            dtype=self.alpha_raw.dtype
        )
        s = torch.clamp(s, 1e-8, 1.0 - 1e-8)
        # self.alpha_raw.data = torch.log(s) - torch.log1p(-s)
        self.alpha_raw.data.fill_(torch.log(s) - torch.log1p(-s))


# TODO: Add comments related to "vmap" compatibility issues
class KANLinear(nn.Module):
    def __init__(
        self,
        layer_idx, 
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=nn.SiLU,
        grid_eps=0.02,
        grid_range=[0, 1], 
        enable_gating=True,
        gate_hidden_factor=1,
        enable_coord_transform=True,  # new
        coord_transform_eps=1e-4
    ):
        super(KANLinear, self).__init__()
        self.layer_idx    = layer_idx
        self.in_features  = in_features
        self.out_features = out_features
        self.grid_size    = grid_size
        self.spline_order = spline_order
        
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

        # Gating
        self.enable_gating = enable_gating
        if enable_gating:
            hidden_dim      = int(in_features * gate_hidden_factor)
            self.gate_layer = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, in_features)
            )

        # coordinate transform module (per-dim monotone mapping)
        self.enable_coord_transform = enable_coord_transform
        if self.enable_coord_transform:
            self.coord_transform = CoordTransform(
                in_features, 
                B=1.0, 
                min_alpha=1e-4, 
                max_alpha=2.0
                # eps=coord_transform_eps, 
                # min_alpha=1e-4, 
                # max_alpha=5.0
            )

        self.scale_noise                    = scale_noise
        self.scale_base                     = scale_base
        self.scale_spline                   = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation                = base_activation()
        self.grid_eps                       = grid_eps

        self.reset_parameters()


    @torch.no_grad()
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        noise = (
            (
                torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                - 1 / 2
            )
            * self.scale_noise
            / self.grid_size
        )
        self.spline_weight.data.copy_(
            (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
            * self.curve2coeff(
                self.grid.T[self.spline_order : -self.spline_order],
                noise,
            )
        )
        if self.enable_standalone_scale_spline:
            # nn.init.constant_(self.spline_scaler, self.scale_spline)
            nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)
            
        if self.enable_gating:
            # That yields gates ≈ 0.5 open — stable, differentiable, and fully trainable.
            for m in self.gate_layer:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.constant_(m.bias, 0.0)
            # nn.init.constant_(self.gate_layer[-1].bias, 2.0) # ≈ 0.88
        
        if self.enable_coord_transform:
            self.coord_transform.init_alpha_raw(alpha_desired=1.2)

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = (
            self.grid
        )  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    @staticmethod
    def _tikhonovReg(A: torch.Tensor):
        # A: shape (n_in, N, n_basis)
        # svals: shape (n_in, m) from torch.linalg.svdvals(A)
        svals = torch.linalg.svdvals(A)          # shape (n_in, m)
        sigma_max_sq = (svals[:, 0] ** 2)        # assuming svals sorted desc
        sigma_min_sq = (svals[:, -1] ** 2)
        
        kappa_target = 1e3
        lambda_min = 1e-12 if A.dtype == torch.float64 else 1e-8
        # Prevent absurdly large lambda:
        lambda_max_factor = 1e-2
        
        num = sigma_max_sq - kappa_target * sigma_min_sq
        den = (kappa_target - 1.0)
        lam = torch.clamp(num / den, min=0.0)   # if num <= 0 -> lam = 0
        
        # enforce lower/upper caps
        lam = torch.maximum(lam, torch.full_like(lam, lambda_min))
        lam = torch.minimum(lam, lambda_max_factor * sigma_max_sq)
        
        # Build per-feature regularizer and add to AtA
        n_in, n_basis = A.shape[0], A.shape[2]
        I = torch.eye(n_basis, device=A.device, dtype=A.dtype).unsqueeze(0).expand(n_in, -1, -1)
        return lam.view(n_in, 1, 1) * I
    
    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(
            0, 1
        )  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        
        # Calculate the minimum singular value
        lmbda = KANLinear._tikhonovReg(A)
        # Use Tikhonov regularization to avoid ill-conditioned B-spline matrix
        At     = A.transpose(1, 2) # (in_features, grid_size + spline_order, batch_size)
        A_reg  = At @ A # (in_features, grid_size + spline_order, grid_size + spline_order)
        A_reg  = A_reg + lmbda # lmbda[:, None, None] * I
        B_reg  = At @ B
        # Check out if there is any condition number of 'inf' value
        cndNum = torch.linalg.cond(A_reg) # (in_features)
        if torch.any(torch.isinf(cndNum)):
            sep = "+"*30
            warnings.warn(
                f"{sep}\n"
                f"An inf value detected within the cndNum of B-spline basis: \n"
                f"\t-{cndNum}"
                f"{sep}"
            )
            sys.stderr.flush()
        # Run a least square algorithm to invert A_reg in an approximate manner
        solution = torch.linalg.lstsq(
            A_reg, B_reg
        ).solution  # (in_features, grid_size + spline_order, out_features)
        
        result = solution.permute(
            2, 0, 1
        )  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def _spline_activation_scale(self, x: torch.Tensor, bases: torch.Tensor, sw: torch.Tensor):
        """
        Computes the forward-spline scale ratios:
        scale_i = std(spline_output_i) / std(input_i)
        Returns vector of shape (in_features,)
        """
        # x is the *transformed* input before computing splines
        # shape: (batch, in_features)
    
        # pre-activation std per dimension
        std_in = torch.std(x, dim=0) + 1e-12               # (in,)
        
        # per-input-dimension spline output, before summing over out_features
        # (batch, in)
        spline_out_per_dim = torch.einsum(
            "b i c, o i c -> b i o", bases, sw
        ).mean(dim=-1)                                     # average over outputs
    
        std_out = torch.std(spline_out_per_dim, dim=0)     # (in,)
    
        return std_out / (std_in + 1e-12)
    
    def forward(self, x: torch.Tensor, is_vmap_call: bool=False):
        assert x.size(-1) == self.in_features
        original_shape = x.shape
        x = x.reshape(-1, self.in_features)

        if self.enable_gating:
            gate    = torch.sigmoid(self.gate_layer(x))
            x_trans = gate * x
        else:
            x_trans = x

        base_output = F.linear(self.base_activation(x_trans), self.base_weight)

        if self.enable_coord_transform:
            x_trans = self.coord_transform(x)
        else:
            x_trans = x

        bases         = self.b_splines(x_trans) # (batch, in, gs + so = coeff)
        sw            = self.scaled_spline_weight
        spline_output = F.linear(
            bases.view(x.size(0), -1), # (batch, in * coeff)
            sw.view(self.out_features, -1), # (out, in * coeff)
        ) # (batch, out)
        # --- record forward activation scales (no grad breaks) ---
        self._last_scale = self._spline_activation_scale(x_trans, bases, sw) # (in)

        output = base_output + spline_output
        output = output.reshape(*original_shape[:-1], self.out_features)
        if is_vmap_call: # Necessary output for 'vmap' compatibility
            return output, self._last_scale # Required, without a broken computational graph on it
        return output
    
    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=1e-4):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        if self.enable_coord_transform:
            x_trans = self.coord_transform(x)
        else:
            x_trans = x
        
        splines = self.b_splines(x_trans)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x_trans, dim=0)[0]
        
        # Use quantiles for more robust grid points
        indices = torch.linspace(0, batch - 1, self.grid_size + 1, device=x.device)
        lower_indices = torch.floor(indices).long()
        upper_indices = torch.ceil(indices).long()
        alpha = indices - lower_indices
        grid_adaptive = (
            (1.0 - alpha).unsqueeze(1) * x_sorted[lower_indices] +
            alpha.unsqueeze(1) * x_sorted[upper_indices.clamp(max=batch-1)]
        )
        
        # grid_adaptive = x_sorted[
        #     torch.linspace(
        #         0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
        #     )
        # ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(
                self.grid_size + 1, dtype=torch.float32, device=x.device
            ).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x_trans, unreduced_spline_output))

    def regularization_loss(
        self,
        last_scale=None, # Necessary input for 'vmap' compatibility
        lambda_scale=1e-2,
        lambda_coef=1e-4,
        lambda_coefdiff=1e-4,
        lambda_entropy=1e-4
    ):
        """
        If the model wiggles too much, increase:
            -lambda_coefdiff -> smoother splines
        	-lambda_scale -> clamp activation blow-up
        If splines “die,” decrease lambda_scale.
        """
        loss = 0.0
        
        # --- (1) spline scale penalty ---
        if self._last_scale is None and last_scale is None:
            last_scale = torch.tensor(0., dtype=self.W.dtype, device=self.W.device)
        elif not(last_scale is None):
            loss += lambda_scale * last_scale.sum()
        else: # If called before "forward", the field is missing
            loss      += lambda_scale * self._last_scale.sum()
            last_scale = self._last_scale
        
        # --- (2) coefficient L1 ---
        coef_l1 = self.spline_weight.abs().sum()
        mask = (coef_l1 > 0.7).float()
        loss += lambda_coef * coef_l1 * mask
    
        # --- (3) smoothness: coef difference penalty ---
        coef_diff = (self.spline_weight[:, :, 1:] - self.spline_weight[:, :, :-1]).abs().sum()
        loss += lambda_coefdiff * coef_diff
    
        # --- (4) entropy of coefficient magnitudes ---
        # treat magnitudes as distribution per layer
        mass = coef_l1 + 1e-12 # TODO: Add it to the arguments
        p = (self.spline_weight.abs() + 1e-12) / mass
        entropy = -torch.sum(p * p.log())
        mask = (entropy > 1.2).float()
        loss += lambda_entropy * entropy * mask
        # loss += lambda_entropy * entropy

        # Return each individual regularizer for logging-purposes (required for 'vmap' compatbility)
        return (
            loss, 
            # Logging info
            last_scale.detach(), 
            coef_l1.detach(), 
            coef_diff.detach(), 
            entropy.detach(), 
            self.base_weight.detach().abs().sum()
        )


# TODO: Add comments related to "vmap" compatibility issues
class KAN(nn.Module):
    def __init__(
        self,
        layers_hidden, 
        is_logging=False, 
        **kwargs
    ):
        super(KAN, self).__init__()
        
        self.layers = nn.ModuleList()
        for i, (in_features, out_features) in enumerate(zip(layers_hidden, layers_hidden[1:])):
            self.layers.append(
                KANLinear(i, in_features,out_features, **kwargs)
            )
        
        # Logging support
        self.is_logging = is_logging
        if is_logging:
            self.logger = KANLogger(len(self.layers), layers_hidden[:-1])

    def forward(
        self, 
        x: torch.Tensor, 
        update_grid=False, 
        margin=1e-4, 
        is_vmap_call: bool=False # Required for 'vmap'-compatibility
    ):
        last_scales = []
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x, margin=margin)
            if is_vmap_call:
                x, s = layer(x, is_vmap_call=True)
                last_scales.append(s)
            else:
                x = layer(x, is_vmap_call=False)
        
        if is_vmap_call:
            return (
                x, # (B, out)
                torch.concatenate(last_scales, dim=0) # (all_in)
            )
        else:
            return x

    def regularization_loss(
        self, 
        last_scales, 
        is_disable_logging=False, 
        is_vmap_call=False, 
        **kwargs
    ):
        loss_list       = []
        last_scale_list = []
        coef_l1_list    = []
        coef_diff_list  = []
        entropy_list    = []
        base_l1_list    = []
        # Collect regularization output across layers
        sc_stIdx = 0
        for layer in self.layers:
            sc_enIdx = sc_stIdx + layer.in_features
            (
                loss, 
                last_scale, 
                coef_l1, 
                coef_diff, 
                entropy, 
                base_l1
            ) = layer.regularization_loss(
                last_scale=None if last_scales is None else last_scales[sc_stIdx:sc_enIdx],
                **kwargs
            )
            loss_list.append(loss)
            last_scale_list.append(last_scale)
            coef_l1_list.append(coef_l1)
            coef_diff_list.append(coef_diff)
            entropy_list.append(entropy)
            base_l1_list.append(base_l1)
            sc_stIdx = sc_enIdx
        loss       = torch.stack(loss_list, dim=0).detach() # For logging-purposes
        last_scale = torch.concatenate(last_scale_list, dim=0) # (all_in)
        coef_l1    = torch.stack(coef_l1_list, dim=0)
        coef_diff  = torch.stack(coef_diff_list, dim=0)
        entropy    = torch.stack(entropy_list, dim=0)
        base_l1    = torch.stack(base_l1_list, dim=0)
        # Logging is delegated to the caller
        if is_vmap_call:
            return (
                sum(loss_list), 
                # Logging info
                loss, 
                last_scale, 
                coef_l1, 
                coef_diff, 
                entropy, 
                base_l1
            )
        # Logging regularization output
        if self.is_logging and not is_disable_logging:
            self.logger.add_log_entry(
                loss, 
                last_scale, 
                coef_l1,
                coef_diff, 
                entropy, 
                base_l1
            )
        # Sum over all KAN layers
        return sum(loss_list)

    def update_grid(self, x: torch.Tensor, margin=1e-4):
        for layer in self.layers:
            layer.update_grid(x, margin=margin)
            x = layer(x)


